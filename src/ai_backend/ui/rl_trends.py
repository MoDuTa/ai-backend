"""저장된 PPO 학습 곡선과 별도 검증한 체크포인트를 구분한다."""

import re
from datetime import datetime, timedelta, timezone

from nicegui import run, ui

from ai_backend.rebalancing.regions import get_region
from ai_backend.rebalancing.resource_scenario import ResourceScenario
from ai_backend.rebalancing.resume_compatibility import normalize_resume_code

from .rl_runs import SavedRun, read_step

KST = timezone(timedelta(hours=9))
METRICS = {
    "reward": "10분 평균 보상",
    "policy_loss": "정책 손실",
    "value_loss": "가치 손실",
    "entropy": "엔트로피",
}
VALIDATION = {
    "rental_rate": "첫 대여 실패율 (%)",
    "return_rate": "첫 반납 실패율 (%)",
    "km": "주행거리 (km)",
    "approved_points": "승인액 (P)",
}


def learning_points(saved: SavedRun):
    steps = 0
    rows = []
    for update in saved.updates:
        steps += update["steps"]
        rows.append(
            {
                "steps": steps,
                "reward": saved.reward(update),
                **{k: update.get(k) for k in METRICS if k != "reward"},
            }
        )
    return rows


def peers(saved, runs):
    """수정 시각은 생성 시각과 다르며, 각 실행의 최신 저장분만 있다."""
    return sorted(
        (
            r
            for r in runs
            if r.policy == saved.policy
            and all(saved.spec[k] == r.spec[k] for k in ("region", "purpose"))
        ),
        key=lambda r: (r.modified, r.run_id),
    )


def settings_diff(before, after):
    diff = []
    for field, label in (("ppo", "PPO"), ("rewards", "보상")):
        a, b = before.spec[field], after.spec[field]
        for k in sorted(a.keys() | b.keys()):
            if a.get(k) != b.get(k):
                diff.append(f"{label} · {k}  {a.get(k, '—')} → {b.get(k, '—')}")
    for field, label in (
        ("seed", "시드"),
        ("predictor_version", "예측기"),
        ("dispatch", "배차"),
        ("mileage_partner", "상대 정책"),
        ("date_split", "날짜표"),
        ("policy", "정책 명세"),
    ):
        if before.spec.get(field) != after.spec.get(field):
            diff.append(f"{label} 변경")
    if before.days != after.days:
        diff.append(f"학습일 변경 · {len(before.days)}일 → {len(after.days)}일")
    return diff


def reference(saved, batch):
    if (
        batch.get("phase") != "validation"
        or batch.get("region") != saved.spec["region"]
        or batch.get("purpose") != saved.spec["purpose"]
        or not saved.has_date_split
        or batch.get("split") != saved.spec["date_split"]
    ):
        return None
    if saved.policy == "T":
        ref = batch.get("truck_model") or {}
        key, step, digest = ref.get("run_id"), ref.get("steps"), ref.get("checksum")
    else:
        key, step, digest = (
            batch.get("model_id"),
            batch.get("model_steps"),
            batch.get("policy_sha256"),
        )
    if key != saved.run_id or type(step) is not int or not 0 < step <= saved.steps:
        return None
    return step, digest


def _same_run_spec(previous: dict, current: dict) -> bool:
    """재개 시 허용한 평가 코드와 PyTorch 빌드 차이만 비교용 사본에 반영한다."""
    if previous == current:
        return True
    normalized = previous.copy()
    normalize_resume_code(normalized, current)
    build = r"\+(cpu|cu[0-9]+)$"
    if re.sub(build, "", normalized["torch"]) == re.sub(build, "", current["torch"]):
        normalized["torch"] = current["torch"]
    return normalized == current


def validation_points(saved):
    """재생 원본 대조는 사용자가 조회할 때만 실행한다. 모델을 실행하지 않는다."""
    from ai_backend.rebalancing.evaluation.independent_comparison import (
        BATCH_SCHEMA,
        MATRIX_SCHEMA,
        RESOURCE_SCHEMA,
        list_batches,
        read_batch,
    )
    from ai_backend.rebalancing.evaluation.tashu_comparison import PROTOCOL

    region = saved.spec["region"]
    folder = get_region(region).run_path(saved.run_id)
    rows, skipped = [], 0
    checked: dict[int, str | None] = {}
    for key in list_batches(region):
        try:
            meta = read_batch(region, key, verify=False)
            ref = reference(saved, meta)
            if not ref or meta["schema"] not in (
                BATCH_SCHEMA,
                MATRIX_SCHEMA,
                RESOURCE_SCHEMA,
            ):
                continue
            step, digest = ref
            if step not in checked:
                # 실패한 단계도 한 번의 조회에서 다시 읽지 않는다.
                checked[step] = None
                checkpoint = read_step(folder, step, region=region, verify_policy=True)
                if (
                    not _same_run_spec(checkpoint.spec, saved.spec)
                    or checkpoint.updates != saved.updates[: len(checkpoint.updates)]
                    or (step == saved.steps and checkpoint.checksum != saved.checksum)
                ):
                    raise ValueError("다른 실행의 체크포인트")
                checked[step] = checkpoint.checksum
            if checked[step] is None or checked[step] != digest:
                raise ValueError("정책 체크섬 불일치")
            batch = read_batch(region, key)
            if batch != meta:
                raise ValueError("검증 중 판본이 변경된 비교표")
            # 지급 모델은 규칙 배차, 트럭은 규칙 지급만 대조한다.
            case = "baseline"
            if "matrix" in batch and batch.get("protocol") != PROTOCOL:
                case = ResourceScenario(region).label
            metrics = batch["reports"][case]["metrics"][saved.policy]
            rows.append(
                {
                    "steps": step,
                    "id": key,
                    "seed": batch["seed"],
                    "case": case
                    if "matrix" in batch
                    else (
                        ResourceScenario.restore(region, batch["resources"]).label
                        if "resources" in batch
                        else "일반 비교"
                    ),
                    "kind": "6정책" if "matrix" in batch else "3정책",
                    "created": batch["created"],
                    "budget": "ON" if batch.get("daily_budget") else "OFF",
                    "km": metrics["distance_m"] / 1000,
                    "approved_points": metrics["approved_points"],
                    **{
                        k: 100 * metrics[k] if metrics[k] is not None else None
                        for k in ("rental_rate", "return_rate")
                    },
                }
            )
        except (ValueError, OSError, KeyError, TypeError, IndexError):
            skipped += 1
    return sorted(rows, key=lambda r: (r["steps"], r["created"])), skipped


def graph(x, values, color, *, connected, active=-1):
    return {
        "animation": False,
        "grid": {"left": 8, "right": 20, "bottom": 6, "top": 16, "containLabel": True},
        "tooltip": {"trigger": "axis", "renderMode": "richText", "confine": True},
        "xAxis": {"type": "category", "data": x, "axisLabel": {"hideOverlap": True}},
        "yAxis": {
            "type": "value",
            "scale": True,
            "splitLine": {"lineStyle": {"color": "#e3ede8"}},
        },
        "series": [
            {
                "type": "line" if connected else "scatter",
                "color": color,
                "symbol": "circle",
                "showAllSymbol": True,
                "data": [
                    {"value": y, "symbolSize": 13 if i == active else 7}
                    for i, y in enumerate(values)
                ],
            }
        ],
    }


def _validation_panel(saved):
    with ui.expansion("저장 단계별 시뮬레이션 검증", icon="fact_check").classes(
        "w-full"
    ):
        ui.label(
            "같은 학습 실행·저장 단계·정책 체크섬·날짜표의 14일 검증만 조회합니다. "
            "E0-A는 규칙 배차, T는 규칙 지급을 적용한 결과입니다."
        ).classes("subtle")
        load = (
            ui.button("검증 기록 대조", icon="sync")
            .props("outline")
            .mark("rl-validation-load")
        )
        status = ui.label().classes("subtle")
        body = ui.column().classes("w-full")

        async def fetch():
            load.disable()
            body.clear()
            status.set_text("비교표와 재생 기록 확인 중…")
            try:
                results, skipped = await run.io_bound(validation_points, saved)
                if body.is_deleted:
                    return
                status.set_text(f"확인한 검증 {len(results)}건 · 대조 실패 {skipped}건")
                if not results:
                    return
                with body:
                    metric = ui.select(
                        VALIDATION, value="rental_rate", label="검증 결과"
                    ).props("outlined dense")
                    chart = ui.echart({}).classes("w-full").style("height:200px")

                    def update():
                        chart.options.update(
                            graph(
                                [f"{r['steps']:,} · {r['id'][:6]}" for r in results],
                                [r[metric.value] for r in results],
                                "#5264d9",
                                connected=False,
                            )
                        )
                        chart.update()

                    metric.on_value_change(update)
                    update()
                    ui.label(
                        "누적 단계 · 비교 ID 순입니다. 검증 조건과 표본이 다를 수 있어 개별 점수만 표시합니다."
                    ).classes("subtle")
                    labels = {
                        "steps": "단계",
                        "id": "비교 ID",
                        "kind": "정책 수",
                        "case": "편성",
                        "seed": "시드",
                        "budget": "일 한도",
                        **VALIDATION,
                    }
                    ui.table(
                        columns=[
                            {"field": k, "name": k, "label": v}
                            for k, v in labels.items()
                        ],
                        rows=[
                            {
                                **r,
                                **{
                                    k: round(r[k], 4) if r[k] is not None else "미산출"
                                    for k in VALIDATION
                                },
                            }
                            for r in results
                        ],
                        row_key="id",
                        pagination=5,
                    ).classes("w-full overflow-x-auto")
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                if not status.is_deleted:
                    status.set_text(f"검증 기록 확인 실패 · {exc}")
            finally:
                if not load.is_deleted:
                    load.enable()

        load.on_click(fetch)


def learning_dashboard(saved, runs, select):
    history = peers(saved, runs)
    idx = next(i for i, r in enumerate(history) if r.run_id == saved.run_id)
    points = learning_points(saved)
    ui.label(f"{saved.policy} 학습 성능 추이").classes("text-lg font-bold")
    ui.label(
        f"같은 지역·정책·실행 용도의 {len(history)}개 실행 · 학습 보상은 저장 당시 가중치로 계산합니다."
    ).classes("subtle")
    with ui.element("div").classes("policy-stats"):
        for label, value in (
            ("누적 단계", f"{saved.steps:,}"),
            ("PPO 갱신", f"{len(points):,}회"),
            ("최근 평균 보상", f"{points[-1]['reward']:,.3f}"),
            ("학습률", f"{saved.spec['ppo']['learning_rate']:g}"),
        ):
            with ui.column().classes("policy-stat"):
                ui.label(label).classes("subtle")
                ui.label(value).classes("text-lg font-bold")
    metric = (
        ui.select(METRICS, value="reward", label="학습 지표")
        .props("outlined dense")
        .mark("rl-curve-metric")
    )
    with ui.element("div").classes("policy-graphs"):
        with ui.column().classes("dashboard-card w-full"):
            ui.label("선택 실행 · 누적 단계").classes("font-bold")
            curve = (
                ui.echart({})
                .classes("w-full")
                .style("height:204px")
                .mark("rl-step-chart")
            )
        with ui.column().classes("dashboard-card w-full"):
            ui.label("실행별 마지막 갱신 · 저장 시각 (KST)").classes("font-bold")
            dates = (
                ui.echart(
                    {}, on_point_click=lambda e: select(history[e.data_index].run_id)
                )
                .classes("w-full")
                .style("height:204px")
                .mark("rl-run-chart")
            )

    def draw():
        key = metric.value
        curve.options.update(
            graph(
                [f"{r['steps']:,}" for r in points],
                [r[key] for r in points],
                "#008875",
                connected=True,
            )
        )
        dates.options.update(
            graph(
                [
                    datetime.fromtimestamp(r.modified, KST).strftime("%y.%m.%d\n%H:%M")
                    for r in history
                ],
                [
                    r.reward(r.updates[-1])
                    if key == "reward"
                    else r.updates[-1].get(key)
                    for r in history
                ],
                "#5264d9",
                connected=False,
                active=idx,
            )
        )
        curve.update()
        dates.update()

    metric.on_value_change(draw)
    draw()
    ui.label(
        "점 선택으로 저장 모델을 전환합니다. 저장 시각은 로컬 파일 수정 기준이며 보상·환경이 다른 실행은 점수로 순위를 매기지 않습니다."
    ).classes("subtle")
    if idx:
        before = history[idx - 1]
        with ui.expansion("직전 저장 실행과 설정 차이", icon="difference").classes(
            "w-full"
        ):
            ui.label(f"{before.run_id} → {saved.run_id}").classes("subtle break-all")
            for line in settings_diff(before, saved) or [
                "비교한 설정에 차이가 없습니다."
            ]:
                ui.label(line).classes("break-all")
    _validation_panel(saved)
