"""학습 플랫폼의 지역별 배포 패키지 화면."""

import json
from datetime import date, datetime
from functools import partial
from pathlib import Path

from nicegui import run, ui

from ai_backend.inference.deployment import DeploymentManifest
from ai_backend.inference.split_package import (
    BundleInputs,
    ModelSource,
    build_split_bundle,
    release_at,
)

from .deployment_models import (
    DeploymentCandidate,
    list_deployment_models,
    policy_candidate,
)
from .deployment_publication import publication_panel
from .workspace_elements import empty_state, workspace_heading


def saved_packages(output: Path, region: str) -> dict[str, Path]:
    root = output / region
    packages = {}
    if root.is_dir():
        for item in root.iterdir():
            try:
                manifest = DeploymentManifest.model_validate_json(
                    (item / "deployment.json").read_bytes()
                )
                if (
                    manifest.release
                    and manifest.region == region
                    and manifest.version == item.name
                ):
                    packages[item.name] = item
            except (OSError, ValueError):
                continue
    return dict(sorted(packages.items(), reverse=True))


def _calendars(path: Path) -> dict[int, Path]:
    files = (path,) if path.is_file() else sorted(path.glob("*.json"))
    return {int(f.stem): f for f in files if f.stem.isascii() and f.stem.isdigit()}


def _to_source(row, steps=None):
    if row is None:
        raise ValueError("필수 모델을 선택하세요.")
    if steps is not None and row.steps != steps:
        raise ValueError("선택한 학습 단계의 조회를 완료하세요.")
    if row.blocked_reason is not None:
        raise ValueError(row.blocked_reason)
    return ModelSource(row.folder, row.manifest_sha256)


def _candidate_key(row: DeploymentCandidate) -> str:
    return f"{row.folder.as_posix()}#{row.manifest_sha256}"


def deployment_workspace(models: Path, drive, region: str, output: Path):
    candidates: dict[str, DeploymentCandidate] = {}
    earlier: dict[str, DeploymentCandidate] = {}
    step_requests: dict[str, object] = {}
    step_errors: dict[str, str] = {}
    busy = False
    pending = False
    packages = {}
    place = "서울" if region == "seoul" else "대전"

    def config(label, *, hint="", value=""):
        field = ui.input(label, value=value).props("outlined dense").classes("w-full")
        if hint:
            field.tooltip(hint)
        return field

    def model_picker(label, *, rule=False):
        return (
            ui.select(
                {"rule": "규칙 배차"} if rule else {},
                value="rule" if rule else None,
                label=label,
                with_input=True,
            )
            .props("outlined dense")
            .classes("w-full")
        )

    def item(picker):
        return candidates.get(picker.value)

    def policy_selection(picker, step):
        row = item(picker)
        if row is None or step.value == row.steps:
            return row
        selected = earlier.get(row.kind)
        if (
            selected is not None
            and selected.folder.parent == row.folder.parent
            and selected.steps == step.value
        ):
            return selected
        return None

    def show_details():
        detail.clear()
        with detail:
            for picker, step in (
                (forecast, None),
                (mileage, mileage_step),
                (truck, truck_step),
            ):
                base = item(picker)
                if base is None:
                    continue
                row = base if step is None else policy_selection(picker, step)
                if row is None:
                    ui.label(
                        step_errors.get(
                            base.kind, "선택한 학습 단계의 정보를 불러오는 중이에요."
                        )
                    ).classes("subtle")
                    continue
                if row.blocked_reason:
                    ui.label(row.blocked_reason).classes("subtle")
                    continue
                text = " · ".join(
                    f"{key.upper()} {value:.3g}" for key, value in row.metrics.items()
                )
                parts = [row.title, row.source]
                if row.steps is not None:
                    parts.append(f"{row.steps:,}스텝")
                ui.label(" · ".join(parts)).classes("font-medium")
                if row.training or row.validation or text:
                    learned = (
                        f"학습 {row.training[0]}~{row.training[-1]}"
                        if row.training
                        else ""
                    )
                    checked = (
                        f"검증 {row.validation[0]}~{row.validation[-1]}"
                        if row.validation
                        else ""
                    )
                    ui.label(
                        " · ".join(filter(None, (learned, checked, text)))
                    ).classes("subtle")
                with ui.expansion(
                    f"입력 열 {len(row.columns)}개", icon="table_chart"
                ).classes("w-full"):
                    ui.label(", ".join(row.columns)).classes("text-sm break-words")
        update_controls()

    def on_pick(kind, picker, step):
        step_requests.pop(kind, None)
        step_errors.pop(kind, None)
        earlier.pop(kind, None)
        row = item(picker)
        step.set_options(
            list(row.available_steps) if row else [], value=row.steps if row else None
        )
        step.set_visibility(row is not None)
        show_details()

    async def load_step(kind, picker, step):
        earlier.pop(kind, None)
        step_errors.pop(kind, None)
        row, selected_step = item(picker), step.value
        request = object()
        step_requests[kind] = request
        show_details()
        if row is None or selected_step is None or selected_step == row.steps:
            return
        try:
            selected = await run.io_bound(
                policy_candidate, region, row.run_id, selected_step
            )
            if selected.kind != kind or selected.folder.parent != row.folder.parent:
                raise ValueError("선택한 실행의 체크포인트가 아닙니다.")
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            if step_requests.get(kind) is request:
                step_errors[kind] = f"학습 단계 조회 실패 · {exc}"
                show_details()
            return
        if (
            step_requests.get(kind) is request
            and item(picker) is row
            and step.value == selected_step
        ):
            earlier[kind] = selected
            show_details()

    def show_coverage(coverage):
        text = (
            f"대여소 ID 연결 {coverage['mapped']:,}곳 · 수요 예측 {coverage['forecast']:,}곳"
            f" · 배차용 평균 {coverage['average']:,}곳 · 모델 범위 밖 {coverage['unmapped']:,}곳"
            f" · 마일리지 센터 미연결 {coverage['mileage_center_unmapped']:,}곳"
        )
        if "truck_mapped" in coverage:
            text += (
                f" · 트럭 T 연결 {coverage['truck_mapped']:,}곳"
                f" · 트럭 T 미연결 {coverage['truck_unmapped']:,}곳"
            )
        return text

    def update_controls():
        selected_mileage = policy_selection(mileage, mileage_step)
        selected_truck = policy_selection(truck, truck_step)
        build_button.set_enabled(
            not busy
            and item(forecast) is not None
            and selected_mileage is not None
            and selected_mileage.blocked_reason is None
            and (
                truck.value == "rule"
                or (
                    selected_truck is not None and selected_truck.blocked_reason is None
                )
            )
        )

    def set_busy(value):
        nonlocal busy
        busy = value
        for field in (
            reload_button,
            check_button,
            forecast,
            mileage,
            mileage_step,
            truck,
            truck_step,
        ):
            field.set_enabled(not value)
        spinner.set_visibility(value)
        update_controls()

    async def refresh():
        nonlocal candidates, packages, pending
        if busy:
            pending = True
            return
        set_busy(True)
        try:
            while True:
                pending = False
                location = drive()
                rows, errors = await run.io_bound(
                    list_deployment_models, models, location, region=region
                )
                refreshed_packages = await run.io_bound(saved_packages, output, region)
                if not pending and drive() == location:
                    break
            for picker in (forecast, mileage, truck):
                picker.set_value(None)
            candidates = {
                _candidate_key(row): row for row in rows if not row.blocked_reason
            }
            packages = refreshed_packages
            for kind, picker, step in (
                ("forecast", forecast, None),
                ("mileage", mileage, mileage_step),
                ("truck", truck, truck_step),
            ):
                options = {"rule": "규칙 배차"} if kind == "truck" else {}
                options.update(
                    {
                        key: f"{row.title} · {row.algorithm} · {row.source}"
                        for key, row in candidates.items()
                        if row.kind == kind
                    }
                )
                picker.set_options(options, value="rule" if kind == "truck" else None)
                if step is not None:
                    on_pick(kind, picker, step)
            count = len(candidates)
            catalog_status.set_text(f"배포 후보 {count}개")
            show_details()
            if not count:
                with detail:
                    empty_state(
                        "이 지역에 배포 규격을 충족하는 모델이 없어요.", "inventory_2"
                    )
            excluded.clear()
            notes = [
                f"{row.title} · {row.blocked_reason}"
                for row in rows
                if row.blocked_reason
            ]
            if notes or errors:
                with (
                    excluded,
                    ui.expansion(
                        f"제외 및 읽기 오류 {len(notes) + len(errors)}건", icon="info"
                    ).classes("w-full"),
                ):
                    for note in notes + errors:
                        ui.label(note).classes("subtle break-all")
            package_picker.set_options(
                list(packages),
                value=package_picker.value
                if package_picker.value in packages
                else None,
            )
            package_warning.set_text("")
        except (OSError, ValueError) as exc:
            catalog_status.set_text(f"목록 조회 실패 · {exc}")
        finally:
            set_busy(False)

    def path(field):
        raw = field.value.strip()
        if not raw:
            raise ValueError(f"{field.label} 경로를 입력하세요.")
        return Path(raw).expanduser().absolute()

    def local_slot(field):
        return datetime.fromisoformat(field.value.strip() + "+09:00")

    async def build():
        nonlocal packages
        if busy or not build_button.enabled:
            return
        set_busy(True)

        def operation(
            selected,
            bundle_version,
            station_csv,
            feature_table,
            average_table,
            calendar_path,
            center_path,
            at,
            evidence,
            neighbor_path,
        ):
            centers = json.loads(center_path.read_bytes()) if center_path else {}
            if not isinstance(centers, dict):
                raise TypeError(
                    "센터 매핑은 서비스 ID와 학습 ID의 JSON 객체여야 합니다."
                )
            c, e, t = selected
            inputs = BundleInputs(
                c,
                e,
                station_csv,
                date.fromisoformat(station_csv.stem),
                feature_table,
                average_table,
                _calendars(calendar_path),
                centers,
                at,
                evidence,
                t,
                neighbor_path,
            )
            return build_split_bundle(output, region, bundle_version, inputs)

        try:
            at = local_slot(slot)
            status.set_text("모델을 복원하고 지정 회차의 입력을 확인하고 있어요.")
            target, coverage = await run.io_bound(
                operation,
                (
                    _to_source(item(forecast)),
                    _to_source(
                        policy_selection(mileage, mileage_step), mileage_step.value
                    ),
                    None
                    if truck.value == "rule"
                    else _to_source(
                        policy_selection(truck, truck_step), truck_step.value
                    ),
                ),
                version.value.strip(),
                path(stations),
                path(features),
                path(average),
                path(calendars),
                path(center_map) if center_map.value.strip() else None,
                at,
                approval.value,
                path(neighbors) if neighbors.value.strip() else None,
            )
        except Exception as exc:  # noqa: BLE001 - 화면에서 파일·모델 검증 실패를 표시한다.
            status.set_text(f"패키지 생성 실패 · {exc}")
        else:
            packages[target.name] = target
            package_picker.set_options(list(packages), value=target.name)
            check_slot.set_value(at.replace(tzinfo=None).isoformat())
            status.set_text("패키지 생성 완료 · " + show_coverage(coverage))
            saved_path.set_text(str(target))
            ui.notify(f"{place} {target.name} 패키지를 저장했어요.", type="positive")
            try:
                refreshed = await run.io_bound(saved_packages, output, region)
            except (OSError, ValueError) as exc:
                package_warning.set_text(f"저장된 패키지 목록 갱신 실패 · {exc}")
            else:
                packages = {**refreshed, target.name: target}
                package_picker.set_options(list(packages), value=target.name)
                package_warning.set_text("")
        finally:
            set_busy(False)
            if pending:
                await refresh()

    async def verify():
        if busy:
            return
        current = packages.get(package_picker.value)
        if current is None:
            ui.notify("확인할 패키지를 선택하세요.", type="warning")
            return
        set_busy(True)
        try:
            _, coverage = await run.io_bound(
                release_at, current, local_slot(check_slot)
            )
            status.set_text("패키지 재검증 완료 · " + show_coverage(coverage))
        except Exception as exc:  # noqa: BLE001 - 모델 로더가 제공한 실패 사유를 표시한다.
            status.set_text(f"패키지 검증 실패 · {exc}")
        finally:
            set_busy(False)
            if pending:
                await refresh()

    with ui.element("div").classes("catalog-layout validation-layout"):
        with ui.element("section").classes("dashboard-card"):
            with ui.row().classes("w-full items-center justify-between"):
                workspace_heading(f"{place} 배포 모델", "inventory_2")
                reload_button = ui.button(
                    "목록 새로고침", icon="refresh", on_click=refresh
                ).props("flat")
            catalog_status = ui.label("모델 목록을 불러오는 중이에요.").classes(
                "subtle"
            )
            forecast = model_picker("수요 예측 · 모델 C 120분")
            mileage = model_picker("마일리지 · E0-A")
            mileage_step = (
                ui.select([], label="마일리지 학습 단계")
                .props("outlined dense")
                .classes("w-full")
            )
            truck = model_picker("트럭 재배치", rule=True)
            truck_step = (
                ui.select([], label="트럭 학습 단계")
                .props("outlined dense")
                .classes("w-full")
            )
            detail = ui.column().classes("w-full gap-1")
            excluded = ui.column().classes("w-full")
            forecast.on_value_change(lambda: show_details())
            mileage.on_value_change(lambda: on_pick("mileage", mileage, mileage_step))
            truck.on_value_change(lambda: on_pick("truck", truck, truck_step))
            mileage_step.on_value_change(
                partial(load_step, "mileage", mileage, mileage_step)
            )
            truck_step.on_value_change(partial(load_step, "truck", truck, truck_step))
            for step in (mileage_step, truck_step):
                step.set_visibility(False)

        with ui.column().classes("w-full items-stretch gap-4"):
            with ui.element("section").classes("dashboard-card"):
                workspace_heading("패키지 생성", "folder_zip")
                with ui.element("div").classes(
                    "grid grid-cols-1 sm:grid-cols-2 gap-3 w-full"
                ):
                    version = config(
                        "배포 판본", hint="영숫자로 시작하는 영숫자·_·- 최대 40자"
                    )
                    slot = config("검증 회차 KST", hint="예시 2026-01-14T08:30:00")
                    stations = config("기준정보 CSV 경로", hint="파일명 YYYY-MM-DD.csv")
                    features = config("운영 피처 Parquet 경로")
                    average = config("배차용 과거 평균 Parquet 경로")
                    calendars = config(
                        "공휴일 JSON 파일 또는 폴더", hint="연도별 YYYY.json"
                    )
                    center_map = config("센터 매핑 JSON 경로 · 선택")
                    neighbors = config("이웃 관계 JSON 경로 · 선택")
                approval = config(
                    "모델 선정·자료 공유 검토 근거", hint="승인받은 이슈나 문서 링크"
                )
                with ui.row().classes("items-center"):
                    build_button = ui.button(
                        "패키지 생성 및 검증", icon="task_alt", on_click=build
                    )
                    spinner = ui.spinner().classes("text-primary")
                    spinner.set_visibility(False)
                status = (
                    ui.label("").classes("subtle break-words").props('role="status"')
                )
                saved_path = ui.label("").classes("subtle break-all")
            with ui.element("section").classes("dashboard-card"):
                workspace_heading("저장된 배포 패키지", "fact_check")
                ui.label(str(output / region)).classes("subtle break-all")
                with ui.row().classes("w-full items-center gap-3"):
                    package_picker = (
                        ui.select([], label="배포 판본", with_input=True)
                        .props("outlined dense")
                        .classes("min-w-44 flex-1")
                    )
                    check_slot = config(
                        "재검증 회차 KST", hint="예시 2026-01-14T08:30:00"
                    )
                    check_slot.classes(remove="w-full", add="min-w-44 flex-1")
                    check_button = ui.button(
                        "재검증", icon="fact_check", on_click=verify
                    ).props("outline")
                package_warning = ui.label("").classes("subtle").props('role="status"')
            publication_panel(region, lambda: packages.get(package_picker.value))
    update_controls()
    return refresh
