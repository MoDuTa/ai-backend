# 서울 전역 재배치 시뮬레이션

강화학습 정책 E/F와 A~G 비교 실험, 검증 결과 및 다음 작업은 [강화학습 작업 기록](../../RF.md)에서 관리합니다.

[공통 엔진](../../src/ai_backend/rebalancing/engine/)은 [공통 자료형](../../src/ai_backend/rebalancing/contracts/)으로 받은 초기 상태와 운행 요청을 10분씩 실행합니다. 기존 대시보드의 하루 재생과 정책 비교는 계속 `simulation/`을 사용합니다. 실제 서울 자료 연결, 정책 학습과 화면 연동은 후속 단계입니다.

## 두 구간 실행 예제

프로젝트 루트에서 `uv run --locked python`으로 Python을 열어 실행할 수 있습니다. 08:10에 002번 대여소로 반납된 자전거가 같은 시각에 다시 대여되는 예입니다.

```python
from datetime import datetime, timedelta, timezone

from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import EventKind, SimulationEngine, Trip

t = datetime(2025, 6, 1, 8, tzinfo=timezone(timedelta(hours=9)))
step = timedelta(minutes=10)
initial = NetworkSnapshot(t, (
    StationState("001", None, 10, 1, True),
    StationState("002", None, 10, 0, True),
))
engine = SimulationEngine(initial, [
    Trip("first", t, t + step, "001", "002"),
    Trip("second", t + step, t + 2 * step, "002", "001"),
])
first = engine.step()
second = engine.step()
assert first.snapshot.by_station["002"].inventory == 0
assert [e.kind for e in second.events] == [EventKind.RETURN, EventKind.RENTAL]
assert [(e.before, e.after) for e in second.events] == [(0, 1), (1, 0)]
```

## 결정과 실행 순서

1. `observe()`는 사건 처리 전의 상태로 한 번 예측합니다. 한국 시간 짝수 시각 정각에는 `full_plan=True`를 전달합니다. 예측기가 없으면 예측 매핑은 비어 있습니다.
2. `plan()`은 지점별 행동을 확정하고 센터 ID 순으로 배차를 요청합니다. 외부에서 `plan(actions)` 또는 `step(actions)`로 행동을 전달하면 해당 구간의 정책 호출을 생략합니다. 빈 사전도 명시적인 입력입니다. 이미 확정한 행동을 다른 값으로 덮어쓸 수 없습니다.
3. `schedule_completion(TruckCompletion(...))`으로 확정 상하차를 등록합니다. 계획을 조회한 후 이번 구간 또는 미래 구간의 작업을 등록할 수 있습니다. 차량별 경로와 실제 완료량을 정하는 일은 호출자가 담당합니다.
4. `step()`은 빠진 결정 단계를 실행하고 `[t, t+10분)`에 속한 사건을 처리합니다. 결과는 확정 계획, 시간순 사건과 다음 경계의 상태입니다. 저장소는 호출자가 연결합니다. 같은 초기 상태와 운행 집합으로 정책을 바꿔 비교하려면 엔진을 새로 만듭니다.

대여 요청은 최초 한 번 정렬합니다. 이후 성공한 대여의 반납과 차량 작업을 우선순위 큐에 넣습니다. 같은 시각에는 반납 → 차량 상하차 → 대여 순서로, 같은 종류는 문자열 ID 순으로 처리합니다. 0초 운행은 대여가 성공한 직후에만 반납할 수 있습니다. 동일한 운행 ID나 차량 완료 ID의 재전송은 한 번만 반영하며, 같은 ID로 내용이 바뀌면 거부합니다.

**현재 모의 규칙과 한계** — 거치대 수 이상이면 추가 반납이나 순증 배치를 막고 기존 초과 재고는 보존합니다. 반납 실패는 사건으로 남기며 재탐색·보류 처리는 03단계에서 연결합니다. 차량 작업은 대여소 재고와 확인 가능한 센터 총량을 검사합니다. 적재량·여유 공간 미확인 시 해당 검사는 생략합니다. 운행 시작 전부터 이동 중인 자전거와 외부 대여소가 포함된 운행은 아직 입력할 수 없습니다. 새 상태에는 직전 10분의 성공한 시민 이용량을 기록하고, 30·60분 집계는 이전 값을 재사용하지 않고 미확인으로 둡니다.

## 한 번의 결정에서 주고받는 값

| 순서 | 인터페이스 | 입력과 출력 |
| --- | --- | --- |
| 1 | `SimulationRepository.load_initial` | 날짜로 당일 시작 상태를 조회합니다. |
| 2 | `DemandPredictor.predict` | 같은 시각의 서울 전체 상태를 받아 대여소 번호별 예상 대여·반납량을 반환합니다. |
| 3 | `MileagePolicy.decide` | 상태, 예측과 재고 기준을 한 번에 읽고 대여소별 마일리지와 선택적인 트럭 개입률을 반환합니다. |
| 4 | `DispatchPolicy.plan` | 전역 결정이 끝나면 센터별로 호출합니다. 소속 지점의 차량별 방문 순서와 배치·수거 계획량을 반환합니다. |
| 5 | `SimulationRepository.save_snapshot` | 실행 ID와 시각으로 구분해 재생용 상태를 저장합니다. |

- **공간 범위** — 당일 기준판의 모든 대여소를 포함합니다. 이용 이력이 없는 지점도 유지합니다. 배열 위치로 결과를 결합하면 안 됩니다. 문자열 번호 `001`과 `1`은 구분합니다. 담당 센터가 미확인이면 `None`을 쓰고, 지정했다면 같은 상태에 해당 센터가 있어야 합니다.
- **시각과 수량** — 결정 시각은 한국 시간 10분 경계입니다. 직전 10·30·60분의 이용량과 현재 재고에서 `None`은 미관측, 0은 관측된 0입니다. 거치대를 초과한 재고도 수량 그대로 보존합니다.
- **예측** — 07:10 기준 앞 두 구간은 07:10~07:40, 07:40~08:10입니다. 전체 계획의 마지막 구간은 08:10~09:10입니다. 시작은 포함하고 끝은 제외합니다. 60~120분을 예측하지 못하면 `last_60m=None`으로 유지합니다.
- **결정** — 미지급, 대여 100P, 반납 100P 중 하나를 선택합니다. 트럭 개입률 `None`은 규칙 배차에 위임하고, 0%는 명시적으로 개입하지 않습니다. 예측·재고 기준·행동이 미제공된 지점은 해당 매핑에서 키를 생략합니다. 미운영 또는 재고 미확인 지점에는 행동을 지정할 수 없습니다.
- **재고 반영** — 트럭 배차는 계획입니다. 엔진은 실제 완료된 작업만 한 번 반영해야 합니다. 센터가 다른 대여·반납도 하나의 서울 상태에서 처리합니다.

## 확장과 검증

`contracts/`와 `engine/`은 Python 표준 라이브러리만 사용합니다. 실제 모델과 Drive는 어댑터에서 연결하고, 강화학습과 평가에서는 동일한 엔진을 사용합니다. 학습 중에는 지도 렌더링이 필요 없습니다.

[계약 테스트](../../tests/rebalancing/test_contracts.py)는 가짜 구현체를 연결해 호출 흐름을 확인합니다. 합성 대여소 3,000곳은 가변 규모를 확인하기 위한 테스트 사례입니다. 실제 서울 전역의 데이터 확보율과 하루 실행 성능은 별도로 측정해야 합니다.

```powershell
uv run --locked pytest -q tests/rebalancing tests/test_seoul_simulation.py tests/test_simulation_workspace.py
```
