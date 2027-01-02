"""서울·대전의 독립 마일리지 실험을 지역별로 실행하고 같은 기록에서 표와 지도를 연다."""

import csv
from io import StringIO
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event

from nicegui import run, ui

from ai_backend.rebalancing.engine.citizens import RESPONSE_MULTIPLIERS
from ai_backend.rebalancing.evaluation.citizen_analysis import citizen_csv
from ai_backend.rebalancing.evaluation.economics import costs_csv
from ai_backend.rebalancing.evaluation.independent_metrics import (
    BATCH_SCHEMA,
    settlement_status,
)
from ai_backend.rebalancing.evaluation.independent_overlap import (
    SERVICE_RATES,
    service_reversals,
)
from ai_backend.rebalancing.fieldops.dispatch_checkpoint import recorded_dispatch
from ai_backend.rebalancing.fieldops.routing_settings import SPLIT_MODES
from ai_backend.rebalancing.fieldops.supply import STAFFING_PERCENTS
from ai_backend.rebalancing.regions import SEOUL
from ai_backend.rebalancing.resource_scenario import (
    BEHAVIORS,
    RESOURCE_SCHEMA,
    RETRY_BEHAVIORS,
    ResourceScenario,
    comparison_scenarios,
)

from .replay_actions import replay_actions
from .rl_dispatch import dispatch_label
from .rl_runs import list_runs

LABELS = {"B": "B · 무지급", "C": "C · 규칙 지급", "E0-A": "E0-A · 학습 정책"}
LABELS.update(
    {"T0": "T0 · T 무지급", "T": "T · T 규칙 지급", "T+E0-A": "T+E0-A · 두 모델"}
)
CONDITIONS = {
    "baseline": "기본",
    "supply_60": "차량 공급 60%",
    "supply_100": "차량 공급 100%",
    "delay_30": "이동 시간 +30%",
    "stock_3": "시작 3대",
    "stock_7": "시작 7대",
}
HEADINGS = {
    "condition": "조건",
    "day": "검증일",
    "policy": "정책",
    "rental_attempts": "대여 시도",
    "rental_failures": "대여 실패",
    "return_attempts": "반납 시도",
    "return_failures": "반납 실패",
    "requests": "공통 요청",
    "abandonments": "포기",
    "potential_points": "잠재 지급(P)",
    "approved_points": "승인(P)",
    "opening_remaining": "시작 잔액(P)",
    "remaining_after_settlement": "정산 후 잔액(P)",
    "exhausted_at": "잔액 0P 최초 관측(KST)",
    "distance_m": "실주행(m)",
    "work_seconds": "작업(초)",
    "overlap_slots": "겹침 회차",
    "matched_qr_slots": "10분 내 QR 처리 회차",
    "completed_visits": "10분 내 작업 완료(건)",
    "overlap_approved_points": "겹침 승인(P)",
    "unknown_slots": "작업 상태 미확인 회차",
    "unknown_approved_points": "작업 상태 미확인 승인액(P)",
    "pending_trips": "자정 미결",
    "unsettled_trips": "마감 미결(건)",
    "unsettled_points": "마감 미정산(P)",
    "settlement_status": "정산 상태",
    "replay_id": "재생 ID",
}


SEOUL_EXPOSURE = {
    "empty_minutes": "고갈(대여소·분)",
    "excess_minutes": "200% 이상(대여소·분)",
    "above_400_minutes": "400% 이상(대여소·분)",
}


def _exposure(batch, condition, policy):
    if batch.get("region") != SEOUL:
        return {}
    rows = [
        r
        for r in batch["rows"]
        if r["condition"] == condition and r["policy"] == policy
    ]
    return {
        k: round(sum(r[k] for r in rows), 1)
        if rows and all(r.get(k) is not None for r in rows)
        else "미기록"
        for k in SEOUL_EXPOSURE
    }


def _dispatch_fields(config):
    # preset만 저장한 구판도 신규 작업을 차량 여력에 따라 분할했다.
    mode = config.get("routing", {}).get("split_mode", "adaptive")
    return {
        "routing_preset": config.get("routing_preset", config.get("preset"))
        or "직접 설정",
        "cadence": config["cadence"],
        "split_mode": SPLIT_MODES[mode],
    }


def _dispatch_summary(config):
    fields = _dispatch_fields(config)
    return f"학습·평가 배차 {fields['routing_preset']} · {fields['cadence']} · {fields['split_mode']} 분할"


def _headings(batch):
    headings = HEADINGS
    if batch.get("calendar"):
        headings = headings | {"pending_trips": "01시 미결"}
    if batch.get("protocol"):
        headings = headings | {
            "day_cap": "일 한도",
            "above_upper_minutes": "S>U(대여소·분)",
            "at_least_400_minutes": "4K 이상(대여소·분)",
        }
        for component in ("C", "E0-A", "T"):
            for band, label in (("day", "일"), ("am", "오전"), ("pm", "오후")):
                headings[f"{component}_{band}"] = f"{component} {label} 정상 판단/기회"
    if (
        batch.get("daily_budget") or batch.get("options", {}).get("budget_pair")
    ) and batch.get("calendar"):
        for index, period in enumerate(("01~24시", "다음 날 00시 이후(정산 포함)")):
            for field, label in (
                ("date", "처리일"),
                ("limit", "일 한도(P)"),
                ("opening_remaining", "일 기초 잔액(P)"),
                ("approved_points", "승인(P)"),
                ("closing_remaining", "일 마감 잔액(P)"),
                ("below_100_at", "100P 미만 시각"),
                ("denied", "일 한도 거절(건)"),
            ):
                headings = headings | {f"calendar_{index}_{field}": f"{period} {label}"}
    elif batch.get("daily_budget"):
        headings = headings | {
            "day_limit": "일일 한도(P)",
            "day_paid": "자정 전 승인(P)",
            "day_remaining": "일일 잔액(P)",
            "day_below_100_at": "일일 잔액 100P 미만 시각",
            "day_denied": "일일 한도 거절(건)",
        }
    if batch.get("region") == SEOUL:
        headings = headings | SEOUL_EXPOSURE | {"return_failures": "첫 반납 실패(보조)"}
    if batch.get("dispatch"):
        headings = headings | {
            "routing_preset": "배차 알고리즘",
            "cadence": "배차 주기",
            "split_mode": "작업 분할 방식",
        }
    if "routing_preset" in batch.get("dispatch", {}):
        headings = headings | {
            "scheduled": "정기 배차 회차",
            "emergency": "긴급 후보 회차",
        }
    if "matrix" in batch or batch.get("protocol"):
        return headings | {
            "common_extra_seconds": "공통 요청 추가 이동(초)",
            "available_peak": "최대 가용(대)",
            "active_peak": "최대 동시 가동(대)",
            "empty_minutes": "고갈(대여소·분)",
            "excess_minutes": headings.get("excess_minutes", "과잉(대여소·분)"),
        }
    if "resources" in batch:
        return headings | {
            "staffing_percent": "편성 유지율(%)",
            "response_multiplier": "수락 배율",
            "behavior": "시민 반응 조건",
            "available_peak": "최대 가용(대)",
        }
    return headings


def daily_rows(batch):
    rows = []
    config = batch.get("dispatch")
    dispatch = _dispatch_fields(config) if config else {}
    headings = _headings(batch)
    for row in batch["rows"]:
        values = {**row["overlap"], **row, "settlement_status": settlement_status(row)}
        values.update(batch.get("resources", {}))
        if batch.get("protocol"):
            values["day_cap"] = "ON" if "daily" in row else "OFF"
            for component, info in (
                row.get("policy_decisions", {}).get("components", {}).items()
            ):
                for band, item in info["application"].items():
                    state = {
                        "pass": "통과",
                        "hold": "보류",
                        "not_applicable": "비대상",
                    }[item["status"]]
                    values[f"{component}_{band}"] = (
                        f"{item['success']}/{item['opportunities']} · {state}"
                    )
        if batch.get("calendar") and "daily" in row:
            for index, part in enumerate(row["calendar_days"]):
                cap = part["daily"]
                values.update(
                    {
                        f"calendar_{index}_{k}": v
                        for k, v in {
                            **cap,
                            "date": part["date"],
                            "approved_points": part["approved_points"],
                            "below_100_at": cap["below_100_at"] or "없음",
                        }.items()
                    }
                )
        elif cap := row.get("daily"):
            values.update(
                day_limit=cap["limit"],
                day_paid=cap["approved_points"],
                day_remaining=cap["closing_remaining"],
                day_below_100_at=cap["below_100_at"] or "없음",
                day_denied=cap["denied"],
            )
        values.update(dispatch)
        if config and "routing_preset" in config:
            values.update(
                scheduled=row["dispatch_rounds"].get("scheduled", 0),
                emergency=row["dispatch_rounds"].get("emergency", 0),
            )
        rows.append({k: values.get(k, "미기록") for k in headings})
    return rows


def daily_csv(batch):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(_headings(batch).values())
    for row in daily_rows(batch):
        writer.writerow(row.values())
    return stream.getvalue()


def _table(labels, rows, key):
    ui.table(
        columns=[{"name": k, "field": k, "label": v} for k, v in labels.items()],
        rows=rows,
        row_key=key,
        pagination=10,
    ).classes("w-full max-w-full overflow-x-auto")


def _rate(rate):
    return "미산출" if rate is None else f"{rate:.2%}"


def _dispatch_label(saved):
    try:
        settings = saved.dispatch
    except (ValueError, KeyError, TypeError):
        return "배차 조건 확인 필요"
    return f"학습·평가 {settings.routing_preset} · {settings.cadence.value} · {SPLIT_MODES[settings.split_mode]} 분할"


def _campaign_report(report):
    days = report["days"]
    active = [d for d in days if d["source"] != "inactive"]
    hours = report["summary"][0]["active"]["slots"] / 6
    ui.label(
        f"서울시 시민참여 C0 모의 비교 · {len(days)}일 중 활성 {len(active)}일 · {hours:g}시간"
    ).classes("text-lg font-semibold")
    ui.label(
        "2025년 검증일에 2026년 지급 규칙을 적용했습니다. C0는 지자체 월 예산 제한 없이 개인 한도를 적용합니다. "
        "같은 조건의 모든 정책에서 판정 가능한 원 요청을 비교합니다. 기존 채택 판정과 지도 재생은 그대로 유지합니다."
    ).classes("subtle")
    with ui.expansion("C0 대상 명단과 적용일 확인").classes("w-full"):
        _table(
            {
                "day": "날짜",
                "kind": "대상 선정 방식",
                "excess": "과다",
                "shortage": "과소",
            },
            [
                {
                    **d,
                    "kind": {
                        "estimated-prior-year-peak-v1": "전년도 재고 추정",
                        "supplied-list": "지정 CSV",
                        "inactive": "미운영",
                    }[d["source"]],
                }
                for d in days
            ],
            "day",
        )
    for scope, title in (("full", "전체 기간"), ("active", "서울시 정책 활성 시간대")):
        ui.label(title).classes("font-semibold")
        if scope == "active":
            ui.label(
                "사업 기간 내 평일 07~09시·17~19시, 공휴일 제외. 대상 지정 여부와 관계없이 서울 전역을 집계합니다. 대여와 반납은 각각의 원 시각을 사용합니다."
            ).classes("subtle")
            if not hours:
                ui.label("해당 기간에 활성 시간대가 없어 성능을 산출할 수 없습니다.")
                continue
        rows = []
        for item in report["summary"]:
            r = item[scope]
            rows.append(
                {
                    "id": f"{item['condition']} · {item['policy']}",
                    "rentals": r["rental_attempts"],
                    "rent_fail": _rate(r["rental_rate"]),
                    "returns": r["return_attempts"],
                    "return_fail": _rate(r["return_rate"]),
                    "requests": r["requests"],
                    "quit": _rate(r["abandonment_rate"]),
                    "points": f"{r['approved_points']:,}",
                    "km": round(r["distance_m"] / 1000, 2),
                    "empty": round(r["empty_minutes"]),
                    "excess": round(r["excess_minutes"]),
                }
            )
        _table(
            {
                "id": "조건 · 정책",
                "rentals": "대여 시도",
                "rent_fail": "첫 대여 실패",
                "returns": "반납 시도",
                "return_fail": "첫 반납 실패",
                "requests": "결말 확인 요청",
                "quit": "최종 포기율",
                "points": "승인 합계(P)",
                "km": "총 km",
                "empty": "고갈(분)",
                "excess": "과잉(분)",
            },
            rows,
            "id",
        )


def _budget_label(batch):
    if batch.get("daily_budget"):
        ui.label(
            "지자체 일일 한도 ON · 월 잔액을 남은 일수로 나눔 · 모의 비교용, C0 제외"
        )
    else:
        ui.label("지자체 일일 한도 OFF · 기존 월 예산 적용")


def _report(batch, open_saved):
    if batch.get("protocol") == "tashu-comparison-v1":
        from ai_backend.rebalancing.evaluation.policy_analysis import pairs_csv

        analysis = batch["analysis"]
        summary = analysis["summary"]
        ui.label(f"대전 01시 · {summary['candidate']} · {summary['verdict']}").classes(
            "font-semibold"
        )
        ui.label(
            f"{batch['batch_id']} · {batch['options']['roster']} · {batch['conflict']} · 시드 {batch['seed']}"
        )
        if batch["options"]["budget_pair"]:
            ui.label("일 한도 OFF·ON 대조 · 같은 요청과 월 배정표 사용")
        else:
            _budget_label(batch)
        if summary["truck_requires_rule_service"]:
            ui.label("단독 T는 규칙 C의 정상 서비스 지원 전까지 진단용입니다.")
        labels = {
            "condition": "조건",
            "base": "기준",
            "policy": "정책",
            "rental_rate_pp": "대여 차이(%p)",
            "return_rate_pp": "반납 차이(%p)",
            "abandonment_rate_pp": "포기 차이(%p)",
            "approved_delta": "승인 차이(P)",
            "km_saved": "절감(km)",
            "screen": "판정",
            "reason": "근거",
        }
        _table(
            labels,
            [
                {**{k: p[k] for k in labels}, "id": i}
                for i, p in enumerate(analysis["pairs"])
            ],
            "id",
        )
        ui.button(
            "비교 CSV",
            icon="download",
            on_click=lambda: ui.download(
                pairs_csv(analysis).encode("utf-8-sig"),
                f"pairs-{batch['batch_id']}.csv",
            ),
        )
        _details(batch, open_saved)
        return
    _budget_label(batch)
    if "campaign" in batch:
        _campaign_report(batch["campaign"])
    uid = batch["batch_id"]
    if batch.get("region") == SEOUL:
        ui.label(
            "서울은 거치대 수를 넘어도 반납을 허용합니다. 첫 반납 실패율은 보조 지표입니다. "
            "400% 이상 시간은 200% 이상 시간에 포함됩니다. 미기록은 0분과 구분합니다."
        ).classes("subtle")
    if "matrix" in batch:
        _matrix_report(batch)
        _details(batch, open_saved)
        return
    report = batch["reports"]["baseline"]
    decision = report["judgment"]
    ui.label(
        f"{batch['model_id']} · {batch['model_steps']:,}단계 · 시드 {batch['seed']} · {len(batch['rows'])} 정책·일"
    ).classes("font-semibold")
    with ui.row().classes("items-center gap-2"):
        ui.label("비교 ID").classes("subtle")
        ui.label(uid).classes("font-mono select-all")
    if (dispatch := batch.get("dispatch")) and "preset" in dispatch:
        ui.label(_dispatch_summary(dispatch))
    elif not dispatch:
        ui.label("이전 비교 기록 · 학습 배차 미기록 · 평가 기본 배차 R02 · R1")
    legacy = batch["schema"] not in (9, "resource-v1", BATCH_SCHEMA, RESOURCE_SCHEMA)
    if (config := batch.get("dispatch")) and "routing_preset" in config:
        ui.label(
            f"{dispatch_label(recorded_dispatch(config))} · OR-Tools {config['ortools_version']}"
        ).classes("subtle")
    if "resources" in batch:
        scenario = ResourceScenario.restore(
            batch["region"],
            batch["resources"],
            legacy=batch["schema"] != RESOURCE_SCHEMA,
        )
        ui.label(
            f"운영 자원 진단 · {scenario.comparison_label(bool(batch.get('calendar')))} · 공식 채택 제외"
        ).classes("font-semibold")
        ui.label(
            "최대 가용 대수는 근무표 기준입니다. 실제 동시 출동 대수와 다를 수 있습니다."
        ).classes("subtle")
    if legacy:
        ui.label(
            "이전 비교표 · 조회 전용입니다. 수치 판정과 비용은 다시 비교하세요."
        ).classes("text-negative")
    else:
        ui.label(f"규칙 C 대비 E0-A   {decision['verdict']} · {decision['reason']}")
    for case in batch["reports"]:
        closing = [r for r in batch["rows"] if r["condition"] == case and r["terminal"]]
        trips = sum(r["unsettled_trips"] for r in closing)
        points = sum(r["unsettled_points"] for r in closing)
        if trips or points:
            note = "비용 합산 보류" if points else "비용은 참고용"
            ui.label(
                f"채택 보류 · {CONDITIONS[case]} 마감 미결 합계 {trips}건 · {points}P · {note}"
            ).classes("text-negative")
    for case, key in service_reversals(batch["sensitivity"]):
        ui.label(
            f"채택 보류 · {CONDITIONS[case]}에서 {SERVICE_RATES[key]} 개선 효과 반전"
        ).classes("text-negative")
    if not legacy and "candidate_service" in decision and decision["verdict"] == "보류":
        service = "충족" if decision["candidate_service"] else "미달"
        efficiency = "충족" if decision["candidate_efficiency"] else "미달"
        ui.label(
            f"수치 기준만 비교 · 서비스 개선 {service} · 운영 효율 {efficiency} · 안전 조건 별도 확인"
        )
    if not legacy:
        ui.label(
            "이 표의 포기율은 모든 비교 정책에서 당일 대여 결과가 확인된 공통 요청만 셉니다. "
            "예정 반납일이 다음 날이어도 포함합니다. "
            "자정을 넘긴 대여 재시도의 최종 결과는 제외합니다."
        ).classes("subtle")
        ui.label(
            "민감도 분석은 정책별로 결과가 확정된 전체 대여 요청을 셉니다. "
            "이월 재시도는 결과가 확정된 날 한 번만 포함하므로 두 포기율을 직접 비교하지 마세요."
        ).classes("subtle")
    ui.label(
        "각 주의 첫날 원장을 초기화하고 이후에는 정책별 승인액과 미결 운행을 이어갑니다."
    ).classes("subtle")
    _table(
        {
            "name": "조건 · 정책",
            "rent": "첫 대여 실패율",
            **({} if batch.get("region") == SEOUL else {"returns": "첫 반납 실패율"}),
            "quit": "포기율(공통 요청)",
            **(SEOUL_EXPOSURE if batch.get("region") == SEOUL else {}),
            "potential": "잠재 지급(P)",
            "approved": "승인(P)",
            "exhausted": "잔액 0P 최초 관측(KST)",
            "km": "주행(km)",
            "excluded": "제외 요청",
            **(
                {"returns": "첫 반납 실패율(보조)"}
                if batch.get("region") == SEOUL
                else {}
            ),
        },
        [
            {
                "name": CONDITIONS[condition] + " · " + LABELS[key],
                "rent": _rate(m["rental_rate"]),
                **_exposure(batch, condition, key),
                "returns": _rate(m["return_rate"]),
                "quit": _rate(m["abandonment_rate"]),
                "potential": m.get("potential_points", "미기록"),
                "approved": m["approved_points"],
                "exhausted": m.get("first_exhausted_at", "미기록") or "미소진",
                "km": round(m["distance_m"] / 1000, 2),
                "excluded": m["excluded_requests"],
            }
            for condition, result in batch["reports"].items()
            for key, m in result["metrics"].items()
        ],
        "name",
    )
    ui.label(
        "잠재 지급액은 개인·예산 제한 전 거래당 최대 300P입니다. 각 검증 주는 별도 원장으로 시작하며 시작 잔액이 0P이면 자정으로 표시합니다. 잔액이 제안액보다 적으면 소진 전에도 표시가 중단됩니다."
    ).classes("subtle")
    _details(batch, open_saved)


def _citizen_panel(batch):
    rows = batch["citizen_summary"]
    with ui.expansion("시민 반응과 마일리지 효율", icon="directions_bike").classes(
        "w-full"
    ):
        ui.label(
            "변경 성공은 제안을 수락한 뒤 대체 지점에서 거래한 건입니다. "
            "원지점 승인에는 반대 방향에서 동선을 바꾼 이용자도 포함됩니다."
        ).classes("subtle")
        ui.label(
            "실패 감소는 같은 조건의 규칙 C 대비 공통 첫 시도 기준입니다. T+E0-A는 T와 비교합니다. "
            "실패가 줄지 않거나 정산이 미결이면 건당 추가 승인액을 표시하지 않습니다. 음수는 절감입니다."
        ).classes("subtle")
        shared = {
            "condition": "조건",
            "response": "대여/반납 계수 · 선택",
            "policy": "정책",
        }
        _table(
            {
                **shared,
                "completed": "변경 성공",
                "approved_points": "승인(P)",
                "original_paid": "원지점(P)",
                "diverted_paid": "유도 지점(P)",
                "retry_paid": "재탐색(P)",
                "original_share": "원지점 비중",
                "points_per_change": "변경 성공당 P",
                "base": "대조",
                "avoided": "실패 감소(건)",
                "additional_points": "추가 승인(P)",
                "points_per_avoided": "실패 감소당 추가 P",
                "closed": "정산",
            },
            [
                {
                    **r,
                    "id": i,
                    "original_share": _rate(r["original_share"]),
                    "closed": "완료" if r["closed"] else "미결",
                    **{
                        key: "미산출" if r[key] is None else round(r[key], 2)
                        for key in ("points_per_change", "points_per_avoided")
                    },
                }
                for i, r in enumerate(rows)
                if r["direction"] == "all"
            ],
            "id",
        )
        ui.label(
            "인지와 후보 유무는 각각 전체 기회에서 집계합니다. 둘 다 충족해야 제안하며 수락률은 수락 건수 ÷ 제안 건수입니다."
        ).classes("subtle")
        _table(
            {
                **shared,
                "direction": "방향",
                "opportunities": "기회",
                "aware": "인지",
                "candidates": "후보 있음",
                "offers": "제안",
                "accepted": "수락",
                "acceptance_rate": "수락률",
                "completed": "변경 성공",
                "failed": "변경 실패",
                "unknown": "재고 미상",
                "free_moves": "무상 재탐색",
                "extra_m": "추가 이동(m)",
                "extra_seconds": "추가 이동(초)",
                "approved_points": "승인(P)",
            },
            [
                {
                    **r,
                    "id": i,
                    "direction": "대여" if r["direction"] == "rental" else "반납",
                    "acceptance_rate": _rate(r["acceptance_rate"]),
                }
                for i, r in enumerate(rows)
                if r["direction"] != "all"
            ],
            "id",
        )
        if rows and "retry_profile" in rows[0]:
            ui.label(
                "서울 고갈 재탐색 · 출발률은 전체 첫 고갈, 성공률은 재고가 확인된 재시도 기준입니다. "
                "보행은 당일 구간만, 최종 포기는 정책 간 결말이 확인된 공통 대여 요청만 셉니다."
            ).classes("subtle")
            _table(
                {
                    "condition": "조건",
                    "policy": "정책",
                    "empty": "첫 고갈",
                    "retry_started": "재탐색 출발",
                    "retry_start_rate": "출발률",
                    "retry_success": "성공",
                    "retry_failure": "실패",
                    "retry_unknown": "미확인",
                    "retry_success_rate": "성공률",
                    "retry_walk_seconds": "재탐색 보행(초)",
                    "common_requests": "공통 요청",
                    "common_abandoned": "최종 포기",
                    "common_abandonment_rate": "포기율",
                },
                [
                    {
                        **r,
                        "id": i,
                        **{
                            key: _rate(r[key])
                            for key in (
                                "retry_start_rate",
                                "retry_success_rate",
                                "common_abandonment_rate",
                            )
                        },
                    }
                    for i, r in enumerate(rows)
                    if r["direction"] == "rental"
                ],
                "id",
            )
        ui.button(
            "시민 반응 CSV",
            icon="download",
            on_click=lambda: ui.download(
                citizen_csv(rows).encode("utf-8-sig"),
                f"citizens-{batch['batch_id']}.csv",
            ),
        )


def _details(batch, open_saved):
    uid = batch["batch_id"]
    if batch.get("region") == SEOUL:
        ui.label(
            "서울은 거치대 수를 넘어도 반납을 허용합니다. 첫 반납 실패율은 보조 지표입니다. "
            "400% 이상 시간은 200% 이상 시간에 포함됩니다. 미기록은 0분과 구분합니다."
        ).classes("subtle")
    if batch.get("citizen_summary"):
        _citizen_panel(batch)
    if batch["costs"]:
        with ui.expansion("비용 민감도와 손익분기점", icon="calculate").classes(
            "w-full"
        ):
            ui.label(
                "승인액 전액 사용 가정입니다. 대전 단가가 없으면 거리 변화와 분기점만 확인하세요."
            ).classes("subtle")
            _table(
                {
                    "pair": "조건 · 비교 기준",
                    "price": "원/km",
                    "km": "절감 km",
                    "net": "순절감(원)",
                    "threshold": "분기점(원/km)",
                    "verdict": "경제성",
                },
                [
                    {
                        "pair": f"{CONDITIONS.get(r['condition'], r['condition'])} · {r['baseline_id']} → {r['candidate_id']}",
                        "price": r["rate_krw_per_km"]
                        if r["rate_krw_per_km"] is not None
                        else "미확정",
                        "km": round(r["km_saved"], 3),
                        "net": r["net_saving_krw"],
                        "threshold": r["reason"]
                        if r["break_even_krw_per_km"] is None
                        else f"{r['threshold_kind']} {r['break_even_krw_per_km']:,.2f}",
                        "verdict": r["cost_result"],
                        "id": i,
                    }
                    for i, r in enumerate(batch["costs"])
                ],
                "id",
            )
            ui.button(
                "비용 CSV",
                icon="download",
                on_click=lambda: ui.download(
                    costs_csv(batch["costs"]).encode("utf-8-sig"), f"costs-{uid}.csv"
                ),
            )
    elif batch.get("protocol"):
        ui.label("승인액과 주행거리를 별도로 비교합니다.")
    else:
        ui.label("미정산 건이 있어 비용 합산을 보류했습니다.")
    with ui.expansion("일별 표와 중복 대응", icon="table_view").classes("w-full"):
        ui.label(
            "겹침은 같은 방향의 트럭 잔량과 마일리지 제안이 겹친 대여소·회차입니다. 겹친 승인액 전체를 낭비로 해석하지 않습니다."
        ).classes("subtle")
        ui.label(
            "트럭 작업 잔량을 확인할 수 없는 제안은 미확인 회차와 승인액으로 따로 표시합니다. "
            "미확인 회차는 겹침 비율 계산에서 제외합니다."
        ).classes("subtle")
        ui.label(
            "10분 안에 일부만 처리한 경우도 QR 처리 회차에 포함합니다. "
            "작업 완료 건수는 마감 당시 잔량을 모두 처리한 방문만 셉니다."
        ).classes("subtle")
        _table(_headings(batch), daily_rows(batch), "replay_id")
        ui.button(
            "일별 CSV",
            icon="download",
            on_click=lambda: ui.download(
                daily_csv(batch).encode("utf-8-sig"), f"days-{uid}.csv"
            ),
        )
    options = {
        r[
            "replay_id"
        ]: f"{r['day']} · {CONDITIONS.get(r['condition'], r['condition'])} · {LABELS[r['policy']]}"
        for r in batch["rows"]
    }
    pick = ui.select(
        options, label="비교표와 연결된 하루", value=next(iter(options))
    ).classes("w-full")

    async def replay():
        await open_saved(pick.value)

    ui.button("선택한 하루 지도 재생", icon="map", on_click=replay)
    replay_actions(batch, pick)


def _operating_model(region, model):
    return bool(
        region == "daejeon"
        and model
        and (model.spec.get("date_split") or {}).get("calendar")
    )


def _execute(
    slot,
    drive,
    region,
    model,
    stress,
    stop,
    queue,
    resources=None,
    truck=None,
    sweep="selected",
    episode_days=None,
    campaign_source=None,
    daily_budget=False,
    capacity_json=None,
    carry_mode=None,
    candidate=None,
    budget_pair=False,
    *,
    models_dir: Path,
):
    from ai_backend.rebalancing.evaluation.independent_comparison import (
        compare_independent,
    )

    if not slot.acquire(blocking=False):
        raise ValueError("이미 다른 시뮬레이션이 실행 중입니다.")
    try:

        def progress(message):
            if stop.is_set():
                raise InterruptedError("비교 중단 · 완료된 하루만 보관했습니다.")
            queue.put(message)

        options = {}
        if _operating_model(region, model):
            from ai_backend.rebalancing.regions import parse_tashu_capacities

            options = {
                "capacities": parse_tashu_capacities(capacity_json),
                "carry_mode": carry_mode,
                "candidate": candidate,
                "budget_pair": budget_pair,
            }
        return compare_independent(
            drive,
            region,
            model.run_id,
            model.steps,
            model.checksum,
            purpose=model.spec["purpose"],
            stress=stress,
            resources=resources,
            truck=truck,
            sweep=sweep,
            models_dir=models_dir,
            **({"campaign_source": campaign_source} if campaign_source else {}),
            **({"daily_budget": True} if daily_budget else {}),
            **({"episode_days": episode_days} if episode_days else {}),
            progress=progress,
            **options,
        )
    finally:
        slot.release()


def independent_workspace(
    region,
    get_drive,
    open_saved,
    slot,
    refresh_saved,
    *,
    models_dir=Path("data/models"),
):
    version = 0
    queue = SimpleQueue()
    stop = Event()
    models = {}
    trucks = {}
    scenarios = [
        ResourceScenario(region, staffing, multiplier, behavior)
        for staffing in (STAFFING_PERCENTS if region == SEOUL else (100,))
        for behavior in BEHAVIORS
        if region == SEOUL or behavior not in RETRY_BEHAVIORS
        for multiplier in (RESPONSE_MULTIPLIERS if behavior == "regional" else (1.0,))
    ]
    choices = {item.label: item for item in scenarios}
    busy = False

    def tick():
        while True:
            try:
                text = queue.get_nowait()
            except Empty:
                return
            if busy:
                status.set_text(text)

    def reset():
        nonlocal version, queue
        if reset_rules:
            reset_rules()
        version += 1
        stop.set()
        # 이전 작업이 중단 신호를 늦게 확인해도 다음 화면으로 진행 문구가 넘어가지 않는다.
        queue = SimpleQueue()
        models.clear()
        trucks.clear()
        if episode is not None:
            episode.set_value(0)
            campaign.set_value("estimate")
        sweep.set_value("selected")
        truck.set_options({"": "T 제외"}, value="")
        resource.set_value("standard")
        stress.set_value(False)
        model.set_options({}, value=None)
        daily_cap.set_value(False)
        capacities.set_value("")
        factors.set_value("selected")
        candidate.set_value("T+E0-A")
        full.set_value(False)
        stock.set_value(False)
        paired.set_value(False)
        history.set_options({}, value=None)
        output.clear()
        status.set_text("목록을 갱신하세요.")

    def reuse(batch):
        saved = models.get(batch["model_id"])
        if (
            busy
            or not saved
            or saved.steps != batch["model_steps"]
            or saved.checksum != batch["policy_sha256"]
        ):
            ui.notify("기록과 동일한 모델과 단계를 불러온 뒤 다시 시도하세요.")
            return
        if episode is not None:
            episode.set_value(0)
            campaign.set_value(batch.get("campaign", {}).get("selection", "off"))
        truck.set_value("")
        model.set_value(saved.run_id)
        stress.set_value(False)
        daily_cap.set_value(batch.get("daily_budget", False))
        resource.set_value(ResourceScenario.restore(region, batch["resources"]).label)
        status.set_text(
            "기록의 모델과 실험 설정을 복사했습니다. 입력 자료는 실행 시 다시 확인합니다."
        )

    def listings():
        from ai_backend.rebalancing.evaluation.independent_comparison import (
            list_batches,
        )

        results = list_batches(region)
        if region == SEOUL:
            from ai_backend.rebalancing.evaluation.seoul_episodes import list_reports

            results.update(list_reports())
        return results

    async def action(kind):
        nonlocal busy, queue
        if busy:
            return
        queue = SimpleQueue()
        current = version
        busy = True
        output.clear()
        stop.clear()
        for control in controls:
            control.disable()
        cancel.set_visibility(kind == "run")
        try:
            from ai_backend.rebalancing.evaluation.independent_comparison import (
                read_batch,
            )

            if kind == "refresh":
                status.set_text("지역별 E0-A 기록 확인 중")
                runs, errors = await run.io_bound(list_runs, region)
                batches = await run.io_bound(listings)
                if version != current:
                    return
                models.clear()
                models.update({r.run_id: r for r in runs if r.policy == "E0-A"})
                trucks.clear()
                trucks.update({r.run_id: r for r in runs if r.policy == "T"})
                truck.set_options(
                    {
                        "": "T 제외",
                        **{
                            k: f"{k} · {r.steps:,}단계 · {_dispatch_label(r)} · {'개발' if r.spec['purpose'] == 'development' else '본 실험'}"
                            + (
                                " · 모델 C " + r.spec["predictor_version"][-8:]
                                if r.spec.get("predictor_version", "").startswith(
                                    "model-c:"
                                )
                                else " · 과거 평균"
                            )
                            for k, r in trucks.items()
                        },
                    },
                    value="",
                )
                model.set_options(
                    {
                        k: f"{k} · {r.steps:,}단계 · {_dispatch_label(r)} · {'개발' if r.spec['purpose'] == 'development' else '본 실험'}"
                        for k, r in models.items()
                    },
                    value=None,
                )
                history.set_options(batches, value=next(iter(batches), None))
                status.set_text(
                    f"정책 {len(models) + len(trucks)}개 · E0-A {len(models)}개 · T {len(trucks)}개 · 비교 {len(batches)}건 · 읽기 오류 {len(errors)}건"
                )
                return
            if kind == "run":
                drive = get_drive()
                if not drive or model.value not in models:
                    raise ValueError("Drive와 E0-A 저장 모델을 선택하세요.")
                operating = _operating_model(region, models[model.value])
                reference = None
                if truck.value:
                    saved = trucks[truck.value]
                    if saved.spec["purpose"] != models[model.value].spec["purpose"]:
                        raise ValueError("E0-A와 T의 개발·본 실험 용도를 맞추세요.")
                    if saved.dispatch != models[model.value].dispatch:
                        raise ValueError(
                            "E0-A와 T의 학습 배차 알고리즘·주기를 맞추세요."
                        )
                    reference = {
                        "run_id": saved.run_id,
                        "steps": saved.steps,
                        "checksum": saved.checksum,
                    }
                length = episode.value if episode is not None else 0
                source = None
                if campaign is not None:
                    if campaign.value == "estimate":
                        source = "estimate"
                    elif campaign.value == "file":
                        source = Path(drive) / "config/rebalancing/seoul/c0/targets.csv"
                status.set_text("월 예산표와 검증일 확인 중")
                key = await run.io_bound(
                    _execute,
                    slot,
                    drive,
                    region,
                    models[model.value],
                    stock.value if operating else stress.value,
                    stop,
                    queue,
                    None
                    if operating or resource.value == "standard"
                    else choices[resource.value],
                    reference,
                    factors.value
                    if operating
                    else sweep.value
                    if truck.value
                    else "selected",
                    length or None,
                    source,
                    daily_cap.value,
                    capacities.value if operating else None,
                    "full" if full.value else "basic",
                    candidate.value if truck.value else "E0-A",
                    paired.value,
                    models_dir=models_dir,
                )
                if key and length:
                    key = "episode-" + key
                if current != version or not key:
                    return
                batches = await run.io_bound(listings)
                if current != version:
                    return
                history.set_options(batches, value=key)
                refresh_saved()
            else:
                key = history.value
                if not key:
                    raise ValueError("비교 기록을 선택하세요.")
            if region == SEOUL and key.startswith("episode-"):
                from ai_backend.rebalancing.evaluation.seoul_episodes import read

                batch = await run.io_bound(read, key.removeprefix("episode-"))
                if current == version:
                    tick()
                    output.clear()
                    with output:
                        _episodes_report(batch)
                    status.set_text("서울 자정 이월 진단 완료")
                return
            batch = await run.io_bound(read_batch, region, key)
            if current == version:
                tick()
                output.clear()
                with output:
                    _report(batch, open_saved)
                    if batch["schema"] == RESOURCE_SCHEMA:
                        ui.button(
                            "이 모델과 진단 설정 다시 사용",
                            on_click=lambda: reuse(batch),
                        ).props("outline")
                status.set_text(f"비교 완료 · {key[:8]}")
        except (
            ImportError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
            RuntimeError,
            EOFError,
        ) as exc:
            if current == version:
                tick()
                status.set_text(f"비교 확인 필요 · {exc}")
        finally:
            busy = False
            cancel.set_visibility(False)
            for control in controls:
                control.enable()

    reset_rules = None
    if region == SEOUL:
        from .mileage_comparison import rule_workspace

        reset_rules = rule_workspace(get_drive, slot)

    with (
        ui.expansion("E0-A · 14일 정책 비교", icon="compare_arrows")
        .classes("w-full")
        .mark("independent-validation")
    ):
        ui.label(
            "서울 2025.01.13~19 · 09.04~10"
            if region == SEOUL
            else "대전 2026.01.12~18 · 08.08~14"
        ).classes("text-lg font-semibold")
        ui.label(
            "B 무지급 · C 규칙 지급 · E0-A 학습 정책 모두 선택한 모델의 학습 배차 조건으로 비교합니다. 일반 비교에서 민감도 검사를 선택하면 C와 E0-A를 추가로 비교합니다."
        ).classes("subtle")
        refresh = ui.button(
            "독립 정책·결과 불러오기", on_click=lambda: action("refresh")
        ).props("outline")
        model = ui.select({}, label="이 지역의 E0-A 모델").classes("w-full")
        truck = ui.select(
            {"": "T 제외"},
            label="트럭 T 모델 · 선택하면 3개 정책 추가"
            if region == SEOUL
            else "트럭 T 모델 · 선택하면 6개 정책 비교",
            value="",
        ).classes("w-full")
        ui.label(
            "T0는 무지급, T는 규칙 지급, T+E0-A는 학습 지급입니다. 세 조합은 같은 T를 사용합니다."
        ).classes("subtle")
        profile = "서울 대여 M0 · 반납 M1" if region == SEOUL else "대전 대여·반납 M0"
        ui.label(
            f"{profile} · 기본은 최대 효용입니다. 거리 우선은 진단 전용입니다."
        ).classes("subtle")
        resource = ui.select(
            {"standard": "일반 비교", **{k: "자원 진단 · " + k for k in choices}},
            label="운영 자원 실험 조건",
            value="standard",
        ).classes("w-full")
        ui.label(
            (
                "서울은 재배치 업무 비중 80%의 근무표에서 편성을 줄입니다. "
                if region == SEOUL
                else "대전은 모의 차량 1대를 유지합니다. T 제외 시 자원 진단은 42건입니다. "
            )
            + "수락 0배에서도 원래 이용에 따른 적립은 유지됩니다."
        ).classes("subtle")
        daily_cap = ui.checkbox("지자체 일일 한도 적용", value=False)
        ui.label(
            "기본은 월 예산만 적용합니다. 켜면 매일 자정에 월 잔액을 오늘 포함 남은 일수로 나눕니다. 학습과 서울 C0는 그대로 유지합니다."
        ).classes("subtle")
        stress = ui.checkbox(
            "공급 60%·100%, 이동 지연 30% 포함"
            if region == SEOUL
            else "초기 재고 3·7대 포함 · 총 98건"
        )

        modes = {
            "selected": "선택 조건과 기본 편성 대조",
            "sensitivity": "시민 반응 5조건 · 수락 1·0.5·0배 및 대여·반납 계수 비교",
            "candidate": "선택한 편성에서 최대 효용과 거리 우선 비교 · 수락 1배",
            "response": "선택한 편성에서 수락 1·0.5·0배 일괄 비교",
        }
        if region == SEOUL:
            modes["retry"] = (
                "서울 고갈 재탐색 4조건 · 거리별 1배·0.5배·없음·300m 항상 이동"
            )
            modes["staffing"] = "편성 100·90·80·70% 일괄 비교 · 수락 1배 고정"
        sweep = ui.select(
            modes,
            label="정책 실험 범위" if region == SEOUL else "6개 정책 실험 범위",
            value="selected",
        ).classes("w-full")
        sweep.set_visibility(False)
        with ui.column().classes("w-full gap-2") as operating_panel:
            capacities = ui.textarea(
                "대전 01시 · 학습과 동일한 지점별 K (JSON)"
            ).classes("w-full")
            candidate = ui.select(
                ["E0-A", "T", "T+E0-A"], label="비교 후보", value="T+E0-A"
            )
            stock = ui.checkbox("DJ-A·C, 전체 이월, 시민 반응 대조 포함")
            full = ui.checkbox("기본 이월에 전체 이월 추가")
            factors = ui.select(
                {
                    "selected": "기본",
                    "sensitivity": "시민 반응 대조",
                    "tashu_factors": "시민 반응 요인별 대조",
                },
                label="추가 민감도",
                value="selected",
            )
            paired = ui.checkbox("일 한도 ON·OFF 쌍으로 비교")
        operating_panel.set_visibility(False)
        estimate = ui.label().classes("subtle")

        episode = None
        campaign = None
        if region == SEOUL:
            campaign = ui.select(
                {
                    "estimate": "C0 포함 · 전년도 재고에서 명단 추정",
                    "file": "C0 포함 · 지정 명단 CSV",
                    "off": "C0 제외 · 기존 비교",
                },
                value="estimate",
                label="서울시 시민참여 마일리지",
            ).classes("w-full")
            ui.label(
                "추정에는 전년도 재고·거치대 자료가 필요합니다. 지정 명단은 Drive의 config/rebalancing/seoul/c0/targets.csv를 사용합니다."
            ).classes("subtle")
            episode = ui.select(
                {
                    0: "기존 14일 비교",
                    3: "각 주 첫 3일 · 독립일과 물리 연속 비교",
                    7: "각 주 7일 · 독립일과 물리 연속 비교",
                },
                value=0,
                label="서울 검증 방식",
            ).classes("w-full")

        def change_condition():
            operating = _operating_model(region, models.get(model.value))
            operating_panel.set_visibility(operating)
            if operating:
                from ai_backend.rebalancing.engine.operating import training_basis
                from ai_backend.rebalancing.evaluation.tashu_comparison import schedule

                for control in (resource, stress, sweep):
                    control.set_visibility(False)
                candidate.set_visibility(bool(truck.value))
                full.set_visibility(not stock.value)
                try:
                    roster, conflict, _ = training_basis(
                        models[model.value].spec["inputs"]["days"]
                    )
                    cases = schedule(
                        truck=bool(truck.value),
                        roster=roster,
                        candidate=candidate.value if truck.value else "E0-A",
                        stress=stock.value,
                        sweep=factors.value,
                        carry_mode="full" if full.value else "basic",
                        daily_budget=daily_cap.value,
                        budget_pair=paired.value,
                    )
                except (ValueError, KeyError, TypeError):
                    estimate.set_text("선정 편성과 저장 조건을 확인하세요.")
                    return
                count = 14 * sum(len(case["policies"]) for case in cases.values())
                estimate.set_text(
                    f"01시 · {roster} · {conflict} · 7일씩 두 주 · 총 {count}건"
                )
                return
            length = episode.value if episode is not None else 0
            extra = int(campaign is not None and campaign.value != "off")
            if episode is not None:
                execute.set_text("자정 이월 진단 시작" if length else "14일 비교 시작")
            if length:
                stress.set_value(False)
                resource.set_value("standard")
                sweep.set_value("selected")
                for control in (resource, stress, sweep):
                    control.set_visibility(False)
                count = length * 4 * ((6 if truck.value else 3) + extra)
                estimate.set_text(
                    f"두 주간을 따로 시작합니다. 기본 편성 · 총 {count}건 · 진단 전용 · 지도 재생 및 채택 판정 제외"
                )
                return
            standard = resource.value == "standard"
            if not standard or truck.value:
                stress.set_value(False)
            stress.set_visibility(standard and not truck.value)
            sweep.set_visibility(bool(truck.value))
            resource.set_visibility(not truck.value or sweep.value != "staffing")
            if truck.value and sweep.value == "sensitivity":
                resource.set_label(
                    "편성만 사용 · 지역 기준, 저반응, 무반응, 반납 교체, 양방향 M1"
                )
            elif truck.value and sweep.value == "retry":
                resource.set_label("편성만 사용 · 수락 1배 고정, 대여 재탐색만 변경")
            elif truck.value and sweep.value == "candidate":
                resource.set_label("편성만 사용 · 후보 선택 방식 2종 비교")
            elif truck.value and sweep.value == "response":
                resource.set_label("편성만 사용 · 지역 기준 계수, 수락 1·0.5·0배")
            else:
                resource.set_label("운영 자원 실험 조건")
            if truck.value:
                target = (
                    ResourceScenario(region) if standard else choices[resource.value]
                )
                count = len(comparison_scenarios(target, sweep.value))
                if campaign is not None:
                    estimate.set_text(
                        f"기본 편성부터 {count}개 조건 · 총 {(84 + 14 * extra) * count}건 · C0는 비교표 전용입니다."
                        if extra
                        else f"{count}개 조건 · 총 {84 * count}건"
                    )
                    return
                estimate.set_text(
                    f"기본 편성부터 {count}개 조건 · 총 {84 * count}건의 하루 재생을 저장합니다. 자원 진단은 공식 채택에서 제외됩니다."
                )
            elif campaign is not None:
                count = (126 if stress.value else 42) + (
                    56 if stress.value else 14
                ) * extra
                estimate.set_text(
                    f"총 {count}건" + (" · C0는 비교표 전용입니다." if extra else "")
                )
            else:
                estimate.set_text("")

        if region == "daejeon":
            for field in (model, candidate, stock, full, factors, paired, daily_cap):
                field.on_value_change(change_condition)
        sweep.on_value_change(change_condition)
        resource.on_value_change(change_condition)
        truck.on_value_change(change_condition)
        with ui.row():
            execute = ui.button(
                "14일 비교 시작", icon="play_arrow", on_click=lambda: action("run")
            )
            cancel = ui.button("비교 중단", on_click=stop.set)
            cancel.set_visibility(False)
        if episode is not None:
            episode.on_value_change(change_condition)
            campaign.on_value_change(change_condition)
            stress.on_value_change(change_condition)
            change_condition()
        status = ui.label("저장 모델 또는 과거 결과를 불러오세요.").classes("subtle")
        history = ui.select({}, label="저장된 독립형 비교 기록").classes("w-full")
        history.on_value_change(lambda: output.clear())
        show = ui.button("비교표 열기", on_click=lambda: action("show"))
        output = ui.column().classes("w-full gap-3")
        controls = (
            model,
            capacities,
            candidate,
            stock,
            full,
            factors,
            paired,
            daily_cap,
            truck,
            sweep,
            history,
            show,
            execute,
            stress,
            refresh,
            resource,
            *((episode, campaign) if episode is not None else ()),
        )
        ui.timer(0.5, tick)
    return reset


def _matrix_report(batch):
    from ai_backend.rebalancing.evaluation.policy_analysis import pairs_csv

    from .policy_dashboard import policy_dashboard

    truck = batch["truck_model"]
    forecast = batch.get("forecast", {})
    analysis = batch["analysis"]
    reference = ResourceScenario(batch["region"]).comparison_label(
        bool(batch.get("calendar"))
    )
    ui.label("6개 정책 성능 분석 · 공식 채택 제외").classes("text-lg font-semibold")
    if forecast.get("model"):
        ui.label(
            f"공통 배차 예측기 · 모델 C {forecast['algorithm']} · {forecast['model'][-8:]} · 회고 실험"
        )
    else:
        ui.label("공통 배차 예측기 · 과거 평균")
    if dispatch := batch.get("dispatch"):
        ui.label(_dispatch_summary(dispatch))
    ui.label(
        f"E0-A {batch['model_id']} ({batch['model_steps']:,}단계) · T {truck['run_id']} ({truck['steps']:,}단계) · T 학습 당시 지급 {truck['training_partner']['policy']} · 시드 {batch['seed']}"
    )
    ui.label(batch["batch_id"]).classes("font-mono select-all subtle")
    policy_dashboard(batch)

    def delta(x):
        return "미산출" if x is None else f"{x:+.3f}"

    if batch["sweep"] == "staffing":
        ui.label("기본 편성 C 대비 허용 범위에 든 최저 시험 편성 · 수락 1배").classes(
            "font-semibold"
        )
        ui.label(
            "  /  ".join(
                f"{name} {value}%" if value is not None else f"{name} 확인 안 됨"
                for name, value in analysis["min_tested_staffing"].items()
            )
        )
    ui.label("기본 편성의 규칙 C 대비 T+E0-A").classes("font-semibold")
    for p in analysis["pairs"]:
        if (
            p["base_condition"] == reference
            and p["base"] == "C"
            and p["policy"] == "T+E0-A"
        ):
            ui.label(
                f"{p['condition']} · {p['screen']} {p['reason']} · 대여 실패 {delta(p['rental_rate_pp'])}%p · 반납 실패 {delta(p['return_rate_pp'])}%p · 승인 {p['approved_delta']:+,}P · 거리 절감 {p['km_saved']:,.2f}km"
            )
    ui.label("트럭 T만 운용할 때 마일리지를 더한 효과").classes("font-semibold")
    for p in analysis["pairs"]:
        if (
            p["base_condition"] == p["condition"]
            and p["base"] == "T0"
            and p["policy"] == "T+E0-A"
        ):
            ui.label(
                f"{p['condition']} · 대여 실패 {delta(p['rental_rate_pp'])}%p · 반납 실패 {delta(p['return_rate_pp'])}%p · 포기 {delta(p['abandonment_rate_pp'])}%p · 승인 {p['approved_delta']:+,}P"
            )
    limits = batch["criteria"]
    ui.label(
        f"실패율 증가 허용 {limits['tolerance_pp']}%p(피크 포함) · 포기율 증가 불허 · 권역 {limits['max_center_pp']}%p · 추가 이동 {limits['max_extra_seconds']}초. 기준 충족만으로 인력 절감이나 운영 채택을 확정할 수 없습니다."
    ).classes("subtle")
    if any(
        r["terminal"] and (r["unsettled_trips"] or r["unsettled_points"])
        for r in batch["rows"]
    ):
        ui.label(
            "마감 미결이 있습니다. 미정산 조건의 비용 합산은 제외하고 미결 운행의 비용은 참고로만 표시합니다."
        ).classes("text-negative")

    _table(
        {
            "condition": "조건",
            "policy": "정책",
            "rental_rate": "대여 실패",
            **(
                SEOUL_EXPOSURE
                if batch["region"] == SEOUL
                else {"return_rate": "반납 실패"}
            ),
            "abandonment_rate": "포기율(공통 요청)",
            "requests": "공통 요청",
            "excluded_requests": "제외",
            "approved_points": "승인(P)",
            "potential_points": "잠재(P)",
            "km": "주행(km)",
            "work_seconds": "작업(초)",
            "available_peak": "최대 가용",
            "active_peak": "동시 가동 최고",
            "common_seconds_per_request": "공통 추가 이동(초/건)",
            "seconds_per_request": "전체 추가 이동(초/건)",
            **(
                {"return_rate": "반납 실패(보조)"}
                if batch["region"] == SEOUL
                else {"empty_minutes": "고갈(분)", "excess_minutes": "과잉(분)"}
            ),
            "first_exhausted_at": "잔액 0P 최초 관측",
        },
        [
            {
                **r,
                "id": i,
                **_exposure(batch, r["condition"], r["policy"]),
                **{
                    k: _rate(r[k])
                    for k in ("rental_rate", "return_rate", "abandonment_rate")
                },
                **{
                    k: round(r[k], 2) if r[k] is not None else "미산출"
                    for k in ("seconds_per_request", "common_seconds_per_request")
                },
            }
            for i, r in enumerate(analysis["summary"])
        ],
        "id",
    )
    ui.label(
        "가용은 편성표 기준, 동시 가동은 실제 모의 주행·상하차 시간이 겹친 최대 대수입니다. 고갈·과잉은 대여소별 시간을 합산합니다."
    ).classes("subtle")

    with ui.expansion("정책별 차이와 권역별 결과", icon="compare_arrows").classes(
        "w-full"
    ):
        ui.label(
            "실패율과 승인액은 후보 − 기준입니다. 절감은 양수일 때 감소입니다. 대여 개선일은 공통 대여 시도가 있는 날만 셉니다."
        )
        pairs = []
        centers = []
        for i, r in enumerate(analysis["pairs"]):
            label = (
                f"{r['base_condition']} {r['base']} → {r['condition']} {r['policy']}"
            )
            pairs.append(
                {
                    **r,
                    "id": i,
                    "label": label,
                    "days": f"{r['better_days']} / {r['valid_days']}",
                    **{
                        k: delta(r[k])
                        for k in (
                            "rental_rate_pp",
                            "return_rate_pp",
                            "abandonment_rate_pp",
                            "peak_rental_pp",
                            "peak_return_pp",
                            "extra_seconds",
                        )
                    },
                }
            )
            centers.extend(
                {
                    "id": f"{i}-{c}",
                    "label": label,
                    "center": c,
                    **{k: delta(v) for k, v in values.items()},
                }
                for c, values in r["centers"].items()
            )
        changes = {
            "rental_rate_pp": "대여(%p)",
            "return_rate_pp": "반납(%p)",
            "abandonment_rate_pp": "포기(%p)",
        }
        _table(
            {
                "label": "기준 → 후보",
                "screen": "진단",
                "reason": "이유",
                **changes,
                "days": "대여 개선일",
                "peak_rental_pp": "피크 대여(%p)",
                "peak_return_pp": "피크 반납(%p)",
                "extra_seconds": "공통 요청 추가 이동 차이(초/건)",
                "approved_delta": "승인 차이(P)",
                "km_saved": "절감(km)",
                "work_seconds_saved": "작업 절감(초)",
            },
            pairs,
            "id",
        )
        _table({"label": "기준 → 후보", "center": "권역", **changes}, centers, "id")
        ui.button(
            "정책 차이 CSV",
            icon="download",
            on_click=lambda: ui.download(
                pairs_csv(analysis).encode("utf-8-sig"),
                f"pairs-{batch['batch_id']}.csv",
            ),
        )


def _episodes_report(batch):
    _budget_label(batch)
    if "campaign" in batch:
        _campaign_report(batch["campaign"])
    ui.label(
        f"서울 자정 이월 진단 · 각 주 {batch['length']}일 · {batch['model_id']} · 시드 {batch['seed']}"
    ).classes("text-lg font-semibold")
    ui.label(
        "V0는 매일 초기화하고 V2는 주간 첫날에만 초기화합니다. 다음 아침은 첫날을 제외한 07~09시 원 요청입니다. 모든 행에서 같은 날짜의 공통 표본을 사용합니다."
    ).classes("subtle")
    rows = []
    for r in batch["summary"]:
        rows.append(
            {
                "id": r["policy"] + " · " + r["mode"],
                "attempts": r["rental_attempts"],
                "fail": _rate(r["rental_rate"]),
                "quit": _rate(r["abandonment_rate"]),
                "morning": _rate(r["morning"]["rental_rate"]),
                "cost": r["daily_approved"],
                "km": round(r["daily_distance_m"] / 1000, 1),
                "active": _rate(r["activation_rate"]),
                "empty": round(r["daily_empty"]),
                "excess": round(r["daily_excess"]),
            }
        )
    _table(
        {
            "id": "정책 · 방식",
            "attempts": "대여 시도",
            "fail": "첫 대여 실패",
            "quit": "포기",
            "morning": "다음 아침 실패",
            "cost": "당일 승인 합계(P)",
            "km": "당일 km",
            "active": "지급 가능 제안 비율",
            "empty": "고갈(분)",
            "excess": "과잉(분)",
        },
        sorted(rows, key=lambda r: r["id"]),
        "id",
    )
    ui.label(
        "지급 가능 제안은 10분 시작 잔액으로 감당할 수 있는 제안이 한 곳 이상인 회차입니다. 개인별 실제 승인과 구분합니다. V0는 매일, V2는 각 주 마지막 날에만 종료 정산합니다."
    ).classes("subtle")
    with ui.expansion("일별 원장과 자정 수량 검산").classes("w-full"):
        daily_labels = {}
        if batch.get("daily_budget"):
            daily_labels = {
                "day_limit": "일일 한도(P)",
                "day_remaining": "일일 마감 잔액(P)",
                "day_below_100_at": "일일 잔액 100P 미만 시각",
                "day_denied": "일일 한도 거절(건)",
            }
            ui.label(
                "일일 잔액이 100P 미만이면 월 잔액이 남아도 당일 추가 지급이 제한됩니다. "
                "자정 이후 정산은 다음 날 한도에 반영됩니다."
            ).classes("subtle")
        details = []
        for r in batch["rows"]:
            b = r["budget"]
            change = r["boundary_change"]
            daily = {}
            if daily_labels:
                if r["policy"] == "C0":
                    daily = dict.fromkeys(daily_labels, "해당 없음")
                elif cap := b.get("daily"):
                    daily = {
                        "day_limit": cap["limit"],
                        "day_remaining": cap["closing_remaining"],
                        "day_below_100_at": cap["below_100_at"] or "—",
                        "day_denied": cap["denied"],
                    }
                else:
                    daily = dict.fromkeys(daily_labels, "미기록")
            details.append(
                {
                    "id": f"{r['day']} · {r['policy']} · {r['mode']}",
                    "open": "지자체 제한 없음"
                    if r["policy"] == "C0"
                    else b["opening_remaining"],
                    "potential": b["potential_points"],
                    "paid": r["approved_points"],
                    "low": b["below_100_at"] or "—",
                    "stop": b["zero_at"] or "—",
                    **daily,
                    "reset": change["reset_delta"] if change else "—",
                    "error": r["boundary"]["day"]["error"],
                    "pending": r["pending_trips"],
                }
            )
        _table(
            {
                "id": "날짜 · 정책 · 방식",
                "open": "하루 시작 시 월 잔액(P)",
                "potential": "잠재(P)",
                "paid": "정산 포함 승인(P)",
                "low": "월 잔액 100P 미만 시각",
                "stop": "월 잔액 0P 시각",
                **daily_labels,
                "reset": "초기화 증감(대)",
                "error": "보존 오차(대)",
                "pending": "자정 미결",
            },
            details,
            "id",
        )
