"""서울 독립 정책의 저장된 PPO 갱신 기록만 조회한다."""

from collections import Counter
from datetime import date

from nicegui import ui

LABELS = {
    "E0-A": ("미지급", "대여 100P", "대여 200P", "반납 100P", "반납 200P"),
    "T": ("개입 0%", "개입 50%", "개입 100%"),
}
BANDS = {
    "all": "전체",
    "empty": "고갈",
    "middle": "0% 초과~200% 미만",
    "excess": "200% 이상",
}


def _series(row):
    data = row.get("seoul_ppo") or {}
    epochs = row.get("policy_epochs") or []
    last = epochs[-1] if epochs else {}
    return {
        "Entropy": row.get("entropy"),
        "Clip": row.get("clip_fraction") if epochs else None,
        "실제 제한": row.get("effective_clip_fraction") if epochs else None,
        "평균 KL": last.get("mean"),
        "KL P95": last.get("p95"),
        "KL 최대": last.get("maximum"),
        "EV": data.get("explained_variance"),
    }


def _warnings(rows):
    last = rows[-1].get("seoul_ppo") or {}
    notes = []
    if last.get("choice_times") == 0:
        notes.append(
            "마지막 수집에 선택 가능한 시각이 없습니다. 근무 시간과 배차 주기를 확인하세요."
        )
    elif last.get("empty_batches"):
        notes.append(
            "선택 시각이 없는 미니배치가 있습니다. 가치망만 학습한 묶음입니다."
        )
    if last.get("kl_skipped_batches"):
        notes.append("설정한 KL을 넘어 이 수집분의 남은 정책망 갱신을 건너뛰었습니다.")
    if len(rows) >= 3:
        recent = [_series(r) for r in rows[-3:]]
        if all((r["EV"] or 0) < 0 for r in recent):
            notes.append(
                "최근 3회 연속 EV가 음수입니다. 가치 예측과 보상 분포를 확인하세요."
            )
        if all((r["평균 KL"] or 0) > 0.01 for r in recent):
            notes.append(
                "최근 3회 연속 평균 KL이 참고값 0.01을 넘었습니다. 정책 변화 폭을 확인하세요."
            )
        winners = []
        for row in rows[-3:]:
            counts = (
                (row.get("seoul_ppo") or {})
                .get("distribution", {})
                .get("all", {})
                .get("greedy", [])
            )
            if sum(counts) and max(counts) == sum(counts):
                winners.append(counts.index(max(counts)))
        if len(winners) == 3 and len(set(winners)) == 1:
            notes.append(
                "최근 3회 최빈 선택이 한 행동에만 집중됐습니다. 재고별 행동과 검증일 실적을 확인하세요."
            )
    return notes


def _plot(points, names):
    ui.echart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"data": list(names)},
            "grid": {
                "left": 12,
                "right": 16,
                "top": 40,
                "bottom": 10,
                "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "data": [f"{i + 1}회" for i in range(len(points))],
            },
            "yAxis": {"type": "value", "scale": True},
            "series": [
                {"name": name, "type": "line", "data": [p[name] for p in points]}
                for name in names
            ],
        }
    ).classes("w-full h-48")


def _percentages(values, total):
    return " · ".join(f"{n / total:.1%}" for n in values)


def _distribution_rows(data):
    result = []
    for key, label in BANDS.items():
        band = data["distribution"][key]
        total = sum(band["sampled"])
        if total:
            result.append(
                {
                    "band": label,
                    "count": total,
                    "sampled": _percentages(band["sampled"], total),
                    "greedy": _percentages(band["greedy"], total),
                }
            )
    return result


def experience_summary(saved):
    days = {key: Counter() for key in saved.days}
    groups = {}
    holidays = set(saved.spec["holidays"])
    for update in saved.updates:
        rows = (update.get("seoul_ppo") or {}).get("days")
        if not rows:
            return None
        for key, values in rows.items():
            days[key].update(values)
    for key, row in days.items():
        day = date.fromisoformat(key)
        for label in (
            key[:7],
            "월화수목금토일"[day.weekday()] + "요일",
            "공휴일" if key in holidays else "비공휴일",
        ):
            groups.setdefault(label, Counter()).update(row)
    return days, groups


def _experience_panel(saved):
    summary = experience_summary(saved)
    if not summary:
        ui.label("이전 저장분에 날짜별 기록이 없어 전체 순회를 계산할 수 없습니다.")
        return
    days, groups = summary
    completed = [row["episodes"] for row in days.values()]
    ui.label(
        f"완료 {sum(completed):,}일 · 전체 {len(days)}일 중 미완료 {completed.count(0)}일 · 완전 순회 {min(completed)}회"
    )
    ui.label(
        f"선택한 기간 1회 순회 기준 {144 * len(days):,}단계 · 공휴일은 요일과 중복 집계합니다."
    )
    for title, data in (("월·요일·공휴일 분포", groups), ("날짜별 경험", days)):
        with ui.expansion(title).classes("w-full"):
            ui.table(
                columns=[
                    {"name": k, "field": k, "label": label, "sortable": True}
                    for k, label in (
                        ("date", "구분"),
                        ("episodes", "완료 일수"),
                        ("steps", "단계"),
                        ("requests", "원 요청"),
                        ("choice_times", "선택 시각"),
                        ("choices", "지점별 선택"),
                    )
                ],
                rows=[
                    {
                        "date": key,
                        **{
                            k: row[k]
                            for k in (
                                "episodes",
                                "steps",
                                "requests",
                                "choice_times",
                                "choices",
                            )
                        },
                    }
                    for key, row in data.items()
                ],
                row_key="date",
                pagination=20,
            ).classes("w-full overflow-x-auto")


def diagnostics_panel(saved):
    rows = saved.updates
    data = rows[-1].get("seoul_ppo") if rows else None
    if not data or "distribution" not in data:
        ui.label("이 기록에는 서울 PPO 상세 진단이 없습니다.").classes("subtle")
        return
    for note in _warnings(rows):
        ui.label(note).classes("text-amber-900")
    with ui.expansion("서울 PPO 학습 진단", icon="analytics").classes("w-full"):
        ui.label(
            f"마지막 수집 {rows[-1]['steps']:,}시각 중 선택 가능 {data['choice_times']:,}시각 · "
            f"지점별 선택 {data['station_choices']:,}건 · 강제 {rows[-1]['forced_actions']:,}건"
        )
        ui.label(
            f"미니배치 · 정책망 갱신 {data['actor_batches']:,}회 · 선택 없음 {data['empty_batches']:,}회 · "
            f"KL 중단으로 생략 {data['kl_skipped_batches']:,}회"
        )
        if "days" in data:
            _experience_panel(saved)
        points = [_series(row) for row in rows]
        ui.label(
            "마지막 갱신 · "
            + " · ".join(
                f"{k} {v:.4g}" if v is not None else f"{k} 미산출"
                for k, v in points[-1].items()
            )
        ).classes("subtle")
        if len(points) > 1:
            _plot(points, ("Entropy", "Clip", "실제 제한"))
            _plot(points, ("평균 KL", "KL P95", "KL 최대"))
            _plot(points, ("EV",))
        ui.label(
            "KL은 마지막 정책 갱신 반복의 분포 변화입니다. EV는 갱신 전 가치 예측의 설명력이며 목표가 일정하면 미산출입니다."
        ).classes("subtle")
        if data["station_choices"]:
            ui.label(
                "마지막 수집 행동 비율 · " + " / ".join(LABELS[saved.policy])
            ).classes("font-medium")
            ui.table(
                columns=[
                    {"name": k, "label": label, "field": k}
                    for k, label in (
                        ("band", "거치율"),
                        ("count", "선택(건)"),
                        ("sampled", "학습 추첨"),
                        ("greedy", "같은 관측의 최빈 선택"),
                    )
                ],
                rows=_distribution_rows(data),
                row_key="band",
            ).classes("w-full overflow-x-auto")
            ui.label(
                "강제 행동은 제외합니다. 최빈 선택은 수집 당시 같은 입력에서 확률이 가장 높았던 행동입니다. 갱신 후 검증일 성능과 실제 승인·배차는 별도로 확인하세요."
            ).classes("subtle")
