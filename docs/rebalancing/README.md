# 서울·대전 재배치 시뮬레이션

강화학습 정책 E/F와 A~G 비교 실험, 검증 결과 및 다음 작업은 [강화학습 작업 기록](../../RF.md)에서 관리합니다. [⑭ 기간 및 운영 조건](../reinforcement/design.md#기간과-관측-경계)은 다음 판본의 기준입니다. 아래 실행 예시의 A~G와 대전 B·C·E는 기존 기능 확인용입니다. 본 비교는 서울 C~G·대전 C·E이며 대전 운영 목표 F는 별도 연결 검증이 필요합니다.

> **실행 판본과 다음 설계** · 이 문서의 100P 규칙, E 3개·F 9개, 일 예산과 즉시 승인은 기존 실행 기준입니다. [⑪ 행동 명세](../reinforcement/action.md)에서 E 5개·F 15개와 반납 후 적립, [서비스별 협의](../reinforcement/fieldops.md#행동-연동-협의)에서 적용 전 확인 사항을 관리합니다.

[공통 엔진](../../src/ai_backend/rebalancing/engine/)은 [공통 자료형](../../src/ai_backend/rebalancing/contracts/)으로 받은 초기 상태와 운행 요청을 10분씩 실행합니다. 서울 자료는 [입력 모듈](../../src/ai_backend/rebalancing/adapters/seoul.py)에서 읽어 [CityDay](../../src/ai_backend/rebalancing/adapters/base.py)로 변환합니다. [대시보드](dashboard.md#서울대전-정책-학습과-검증-설정)에서 서울은 E·F, 대전은 E를 학습합니다. 두 지역 모두 과거 평균 또는 고정 피처 기반 120분 모델 C를 선택할 수 있습니다. 기존 대여·반납 이력 재생은 계속 `simulation/`을 사용합니다.

하루 성능 측정, A~G 실험과 최종 시험 명령은 `--region seoul`이 기본값입니다. [등록부](../../src/ai_backend/rebalancing/regions.py)에서 지역별로 하루 입력·과거 평균과 모의 센터 수를 지정합니다. 하루 성능 측정은 정각 실측 로더, A~G는 120분 모델 C용 학습셋 경로도 필요합니다. 이 일괄 실험 명령은 서울 전용입니다. 대전은 화면에서 B·C·E의 하루 결과를 각각 저장해 비교합니다. 대전 타슈의 자료 준비 조건은 [지역 확장 준비](../../RF.md#25번-전-지역-확장-준비)에 기록했습니다. 캐시 경로를 직접 지정할 때는 지역마다 다른 폴더를 사용하세요.

## 하루 실행과 성능 측정

공유 Drive의 `bike-ai` 경로를 `MODUTA_DRIVE_ROOT` 또는 `--drive-root`로 지정합니다. 아래 명령은 프로젝트 루트의 PowerShell에서 실행합니다. [하루 입력](#서울-하루-입력과-수량-검증)과 [월별 과거 평균](#예측기-선택)이 필요합니다.

```powershell
uv run --locked python -m ai_backend.rebalancing.benchmark `
    --date 2025-02-12 --mock-centers 6 `
    --cache-dir data/rebalancing_cache `
    --output data/rebalancing-2025-02-12.json
```

트럭 미사용과 모의 배차를 동일한 초기 재고와 수요로 각각 자정부터 다음 날 자정 직전까지 10분씩 144회 실행합니다. 마일리지는 지급하지 않습니다. 진행 상황은 표준 오류에 표시됩니다. `--output`을 생략하면 JSON을 표준 출력에 씁니다. 재실행할 때는 새 보고서 이름을 사용하세요.

| 보고서 항목 | 읽는 법 |
| --- | --- |
| `inputs` | 기준판, 운영 가정, 자정 재고 누락률, 운행 수, 전날 출발 건수와 제외 사유입니다. 운행 제외율 분모에는 전날 출발분과 제외 건도 포함합니다. |
| `cost` | 하루 입력 첫 로드와 같은 캐시 재로드, 평균 프로필 로드, 전체 소요 시간과 프로세스 최대 상주 메모리(바이트)입니다. 첫 로드 비용을 재려면 빈 캐시 폴더를 지정하고 `cache_initially_empty`를 확인합니다. OS나 Drive 캐시는 비우지 않습니다. |
| `scenarios` | `no_truck`과 `mock_dispatch`별 준비 시간, 144단계 실행 시간, 초당 단계, 예측 적용률, 첫 대여·반납과 재시도 결과, 배차, 시작·종료 수량과 보존 오차입니다. 시간은 초 단위이며 단계 속도에서 입력과 엔진 준비 시간은 제외합니다. |
| `hourly_60m` | 정각 실측에 향후 6칸의 과거 평균 순반납량을 더한 값과 현재 재고 유지값을 한 시간 뒤 실측과 비교합니다. 양쪽 실측과 예측이 모두 있는 표본에만 MAE·RMSE를 계산합니다. 예측값을 거치대 수로 자르지 않습니다. |

시뮬레이션 중에는 시점별 모의 재고만 사용합니다. 정각 평가는 별도로 매번 해당 시각의 실측에서 다시 시작합니다. 월말에는 다음 달 자정 자료가 없으면 마지막 한 시간의 평가를 건너뜁니다. `station_coverage`는 운영 가정 지점 중 공통 표본이 한 번이라도 있는 비율이고, `slot_coverage`는 운영 지점 수 × 24시간 중 공통 표본 비율입니다. 분모가 0인 비율과 표본이 없는 오차는 `null`입니다.

**모의 배차 가정**은 좌표가 있는 지점을 서쪽부터 균등하게 나누고 센터마다 적재 한도 15대의 빈 트럭 1대를 두는 것입니다. 현재 재고가 유효한 범위를 3대 이상 벗어나거나 0대 또는 거치대 수 이상이면 후보가 됩니다. 목표량까지 수거·배치할 여력이 있는 곳 중 고갈·포화, 목표와의 차이, 대여소 번호 순으로 한 곳을 고릅니다. 5분 뒤에 실제 수량을 다시 검사하고 작업이 완료된 경우만 재고를 바꿉니다. 실제 이동 거리와 경로를 반영하지 않으므로 이 결과는 엔진 검증용입니다.

## 시민 반납 상한 비교

서울의 새 하루 입력은 거치대 수를 넘는 시민 반납을 허용합니다. 실제 수용 한계가 확인되지 않아 적용한 모의 규칙입니다. 공통 엔진의 기본값은 거치대 수의 100%입니다. 원래 거치대 수는 적정 재고와 트럭 하차 제약에 계속 사용합니다.

```powershell
uv run --locked python -m ai_backend.rebalancing.benchmark --region seoul --drive-root "$drive" --date 2025-07-02 --compare-return-limits --output data/return-limits-20250702.json
```

동일한 하루를 트럭·마일리지 없이 네 번 실행합니다. `scenarios`의 키는 `100%`, `150%`, `200%`, `unlimited`입니다. 유한 상한은 거치대 수에 비율을 곱한 뒤 소수점을 버립니다. 각 조건의 `return_capacity`에서 다음 지표를 확인합니다.

| 항목 | 의미 |
| --- | --- |
| `accepted_above_racks` | 반납 직후 정상 재고가 거치대 수를 초과한 성공 건수. 최초와 재시도를 따로 기록합니다. |
| `over_rack_station_slots` | 구간 시작 시 거치대 수를 초과한 운영 대여소의 10분 표본 수 |
| `excess_bike_slots` | 같은 표본에서 거치대 수를 초과한 자전거 대수의 합계. 10분 단위 근사치입니다. |

거치대 수에 따른 반납 실패를 제거하면 이후 대여와 반납 시도 수도 달라집니다. 실패율과 초과 재고를 함께 해석하세요. [서울 하루 비교 결과](../../RF.md#25-시민-반납-상한과-거치대-수-분리)를 참고하세요.

## 비교 정책과 보상

위와 같은 입력으로 별도 비교 보고서를 만듭니다. `--compare-policies`가 B·C에서 OR-Tools를 실행하므로 `--ortools`는 함께 지정하지 않습니다.

```powershell
uv run --locked python -m ai_backend.rebalancing.benchmark `
    --date 2025-02-12 --mock-centers 6 --compare-policies `
    --output data/policy-comparison-2025-02-12.json
```

| 시나리오 | 마일리지 | 트럭 | 예측기 |
| --- | --- | --- | --- |
| A | 미지급 | 없음 | 재고 이탈 평가에 과거 평균 사용 |
| B | 미지급 | 규칙 배차 | 과거 평균 |
| C | 30분 전망으로 지급 방향 결정 | 규칙 배차 | 과거 평균 |
| D | C와 같은 규칙 | 규칙 배차 | Python에서 전달한 지도학습 예측기 |

CLI는 A~C를 실행합니다. [비교 함수](../../src/ai_backend/rebalancing/evaluation/fleet.py)의 `compare_policies(day, average, supervised=predictor, centers=6, seed=42)`에 `DemandPredictor` 구현체를 주면 D도 실행합니다. 같은 초기 재고·운행·합성 권역을 쓰며 각 실행의 지급 원장과 차량은 독립적입니다. 예측기는 호출 간 이전 시나리오의 상태를 유지하지 않아야 합니다.

[규칙 지급](../../src/ai_backend/rebalancing/policies.py)은 [안전 기준](../reinforcement/inventory-policy.md)에 따라 30분 예상 재고가 0 이하이면 반납 200P, 거치대 수 이상이면 대여 200P를 제안합니다. 그 사이에서는 안전 재고 미만이면 반납 100P, 거치대 수에서 여유 공간을 뺀 값보다 크면 대여 100P, 나머지는 미지급입니다. 전망이나 기준이 없으면 해당 지점에 지급 정책을 발행하지 않습니다. 차량은 기존 FieldOps 규칙에 맡깁니다.

`engine.step().reward`의 `seoul`과 `by_center`에서 10분 단위 원지표를 얻고 `.score()`로 보상을 계산합니다. 하루 JSON은 `scenarios.C.reward.seoul` 같은 경로에 누적 원지표와 점수를 기록합니다. 점수는 0에 가까울수록 좋습니다.

| 항목 | 단위와 귀속 | 차감 가중치 |
| --- | --- | --- |
| `failures` | 판정 가능한 첫 대여·반납 실패 건수. 실제 시도 지점에 귀속 | 1 |
| `abandonments` | 무상 재탐색 기회까지 소진한 최종 대여 포기 건수. 원요청 지점에 귀속 | 1 |
| `empty_minutes` | 운영 중인 대여소에서 실제 모의 재고가 0대인 시간의 합계(개소·분) | 0.002 |
| `excess_minutes` | 거치율이 서울 200%, 대전 100% 이상인 시간의 합계(개소·분) | 0.0005 |
| `approved_points` | 반납 심사로 확정한 P를 각 방향의 거래 지점에 귀속 | 0.0002 |
| `distance_km` | 차량 소속 센터의 실제 모의 주행 km. 공차·복귀·취소 전 주행 포함 | 0.04 |
| `handling_minutes` | 차량별 상하차 작업분. 이동과 대기 제외 | 0.005 |
| `detour_minutes` | 마일리지 유도로 추가된 대여 전 보행·추가 주행·반납 후 보행(명·분). 원요청 지점에 귀속 | 0.01 |

센터가 없는 지점은 `by_center`에서 `center_id: null`로 집계합니다. `most_first_failures`는 첫 실패 건수가 많은 대여소 최대 10곳입니다. 기존 모의 배차는 주행거리 측정이 없어 `distance_measured`가 거짓입니다. 시민 실적의 `citizens` 우회 시간은 무상 재탐색도 포함하므로 보상 항목과 차이가 있습니다.

[보상 판본](../../src/ai_backend/rebalancing/version.py) `city-interval-v4`는 위 여덟 항목에 가중치를 곱한 합계의 음수입니다. `reward.weights`와 `reward.losses`에서 계수와 항목별 손실을 확인합니다. `without_imbalance`는 고갈·과잉을 제외합니다. `half_cost`와 `double_cost`는 지급·주행·작업 계수만 바꿉니다. 가중치는 실험 가정입니다.

- 최초 실패 후 재탐색에 성공하면 1점, 최종 대여 포기까지 확정되면 2점을 차감합니다. 반납 보류(`held_returns`)는 포기에서 제외합니다. 미확인 재고(`unknown_attempts`)와 자정 첫 시도 미결(`pending`)은 성공·실패와 실패율 분모에서 뺍니다. 연속 실행에서는 실제 도착 때 판정합니다.
- 고갈은 재고가 있어야, 과잉은 거치대 수도 양수여야 판정합니다. `empty_coverage_minutes`와 `excess_coverage_minutes`를 따로 기록합니다. 권장 범위 이탈(`imbalance_minutes`)과 무상 재탐색 이동(`retry_minutes`)은 진단에만 사용합니다.
- 차량 작업은 실제 성공한 한 대씩 시간을 반영하고 10분 경계의 진행분은 이미 쓴 시간만 반영합니다. 다음 구간에서 취소돼도 지난 구간의 진행분을 되돌리지 않습니다. 고정 5분 모의 방문과 시간 정보가 없는 수동 완료에는 작업분을 추정하지 않습니다.

### 공통 표본과 사전 판정

서울·대전 하루 검증의 `report.json → requests`에는 원본 대여·반납별 전체 건수, 첫 시도 판정 가능 건수와 실패율, 재고 미확인, 자정 미결, 미시도가 들어갑니다. 대여 실패로 발생하지 않은 반납은 미시도입니다. 이월 운행은 당일 반납만, 외부 이동은 도시 안의 방향만 셉니다. 정책 적용률은 전체 대여소·회차 중 정책이 행동을 정한 비율입니다. 0P 결정도 포함합니다.

서울 일괄 실험의 `summary.json`을 다음 순서로 확인합니다.

1. `metrics → 정책 → requests`에서 정책별 전체 결과를 봅니다. 당일 추가 이동거리와 시간은 보행·추가 주행·재탐색을 합쳐 원 운행 수로 나눕니다. 일별 P95는 추가 이동자 기준이며 기간 요약에는 일별 P95 중 최댓값을 표시합니다.
2. `matched → F-D`처럼 후보와 기준을 고릅니다. 같은 날짜·학습 시드·시민 시드에서 원 운행 ID와 방향으로 짝짓고 건수를 합산합니다. 재탐색에 성공해도 첫 실패는 남습니다. 양쪽 모두 첫 결과가 확인된 요청의 실패율 차이(%p), 한쪽만 판정한 수와 양쪽 모두 제외한 수를 함께 봅니다. `coverage_reduced`가 참이면 후보의 판정 가능 범위가 줄었습니다. 센터는 원래 요청 지점 기준이고 최악의 변화는 센터·방향별 최대 악화 폭입니다. 비교 배열은 파일에 저장하지 않습니다.
3. 최종 대여 포기는 두 정책 모두 대여 결과가 확정된 요청끼리 비교합니다. 추가 완료 건당 증분 P는 양쪽에서 당일 대여 포기 또는 반납 성공까지 확인한 운행의 승인액 차이를 추가 완료 건수로 나눕니다. 추가 완료가 0 이하이거나 분모가 없으면 해당 값은 null입니다. 운영비 비교에는 종료 정산까지 포함한 전체 지급 P와 트럭 km를 각각 사용합니다.

**P68 사전 등록**은 서울 E·F·G 각각을 규칙 D와 비교할 때 사용합니다. 먼저 같은 모델 C와 실행 설정으로 D 하루 검증을 날짜 또는 시민 시드를 바꿔 두 번 이상 저장합니다. 다음 명령에서 ID는 실제 검증 ID로 바꿉니다.

```powershell
uv run --locked --group rl python -m ai_backend.rebalancing.evaluation.p68 "검증ID1" "검증ID2"
```

실패율·포기율·추가 시간·P·km의 범위와 표준편차를 검토한 뒤, 학습 정책 결과를 열기 전에 아래 형식의 로컬 JSON을 작성합니다. 숫자는 형식 예시입니다. 누수·금지 행동·지급 무결성은 별도 검증 근거가 있을 때만 해당 값을 true로 바꿉니다.

```json
{
  "baseline_ids": ["검증ID1", "검증ID2"],
  "criteria": {
    "min_count": 100, "min_coverage": 0.8,
    "min_data_coverage": 0.9, "min_application_rate": 0.8,
    "max_extra_seconds": 10, "max_center_pp": 1,
    "max_points_per_day": 30000, "max_km_per_day": 200,
    "rental_reduction": 0.05, "tolerance_pp": 0.1,
    "cost_growth": 0.1, "cost_reduction": 0.1
  },
  "checks": {"no_leakage": false, "legal_actions": false, "payment_integrity": false}
}
```

기존 `ai_backend.rebalancing.experiments` 명령에 `--p68 data/p68.json`을 추가합니다. 비교 전에 D 보고서 체크섬·모델·코드·실험 조건·시험 경계를 확인합니다. `p68_registration`에 측정값과 기준을 남기고 해당 검증에서 이어지는 최종 시험은 같은 판정표를 사용합니다. 이전에 다른 실행 결과를 열어 봤는지는 자동으로 확인할 수 없습니다.

- 기준 미등록, 공통 표본 수·비율, 센터 근거, 재고 확보율 또는 정책 적용률 부족 시 `p68` 판정을 보류합니다. 0인 기준값에서 상대 감소를 주장하지 않습니다.
- 공통 조건은 사전 검사 통과, 예측 준비, 운행당 추가 시간 증가·센터 악화·일별 P와 km 제한 준수, 반납 실패율 악화 허용치 준수와 포기율 비증가입니다.
- A는 대여 실패율 상대 감소와 두 비용 증가율 제한을, B는 대여 실패율 악화 허용치와 한 비용 이상의 상대 감소 및 나머지 비용 비증가를 검사합니다. 하나 이상을 충족하면 통과합니다. 기존 F 대 E의 `decision`과 일회성 시험 보호는 별도로 유지합니다.

### 자정 이후 정산

[하루 평가](../../src/ai_backend/rebalancing/evaluation/day.py)와 [Gymnasium](../../src/ai_backend/rebalancing/gym_env.py)은 144회 결정 후 `engine.settle_day()`를 호출합니다. 자정 이전에 대여한 운행의 반납과 심사, 진행 중인 차량의 첫 방문과 복귀, 이미 확정된 수동 완료 사건을 처리합니다. 새 대여·외부 유입·정책·배차는 시작하지 않습니다. 대여 전 이동과 후속 미착수 방문은 별도 집계합니다. 추가 반납 제안은 0P로 두며 무상 재탐색은 유지합니다.

- 기본 정산 범위는 00:00 이상 02:00 미만입니다. `SimulationEngine(..., settlement_minutes=120)`에서 10분 단위로 변경합니다. 시한은 P46 실자료 검증 전 가정입니다. 기한에 남은 운행·보류 자전거·미승인 명목액·작업 잔량과 복귀 거리를 보존합니다.
- `final`과 `mileage.approved_points`는 자정 마감 기준입니다. `settlement.midnight`와 `settlement.final`은 정산 전후 집계입니다. `settlement.reward`는 추가분이며 마지막 전이와 하루 보상에 이미 포함됩니다. `mileage.episode_approved_points`는 정산 포함 승인액입니다. 정산 중 발생한 실패는 보상에 반영하되 당일 서비스 실패율과 재고 노출 시간은 자정에서 끊습니다.
- 하루 재생과 `on_step`은 당일 사건만 사용합니다. 개인 원장과 미결 ID는 메모리에서만 보관합니다. 정산을 재호출하면 같은 결과를 반환하고 실행을 재개할 수 없습니다. 연속 검증의 중간 날짜는 `run_day(engine, mock=False, terminal=False)`로 마감만 합니다. 조기 중단 시에도 정산하지 않습니다.
- 정산 비용을 마지막 전이에 모으므로 실제 지연에 따른 추가 할인과 다음 날 출근 효과는 반영되지 않습니다. 이전 체크포인트로 이어 학습할 수 없으며 이전 재생 기록은 보존합니다.

## 가변 대여소 관측과 공동 행동

10분마다 `engine.observe()`가 반환하는 한 시각의 [관측](../../src/ai_backend/rebalancing/observations.py)을 모든 대여소에 사용합니다. 여러 날에 걸쳐 같은 행 번호가 필요하면 `SlotLayout.union(snapshots)`으로 해당 기간의 대여소·센터 ID 합집합을 한 번 만들고 `layout=`에 넘깁니다. 생략하면 현재 ID를 정렬합니다. 고정 목록에서 빠진 신규 ID는 오류로 알려 줍니다.

| 배열 | 의미 |
| --- | --- |
| `stations[N, 43]` | 기본 상태 9개, 적정 재고 11개, 구간별 예측·순재고와 위험·유효성 16개, 미완료 작업과 ETA 7개 |
| `centers[C, 13]` | 차량·적재율·현황 유효성 7개, 시간 주기·요일·주말·공휴일·다음 전체 계획까지의 시간 6개 |
| `center_index[N]`, `joined()[N, 56]` | 담당 센터 행 번호와 대여소별 결합 결과. 미연결은 -1로 표시하며 비활성 행은 0으로 채웁니다. ID는 결합에만 씁니다. |

**본 학습용 77열** · 학습 화면의 `main`은 E와 F 모두 77열을 선택합니다. Python에서는 환경과 모델에 `state_width=77`을 지정합니다. `joined()`는 56열과 공통인 47열, 10·30·60분 실적과 유효성 10열, 이웃 17열, 센터 수급 3열을 [명세 순서](../reinforcement/state.md)로 반환합니다. 최근 실적은 한 방향이라도 빠진 창만 양쪽 모두 제외합니다. 재고 0대는 유효합니다. 한 열이라도 학습일 전체에서 유효 표본이 없으면 해당 열을 표시하고 본 학습과 복원을 중단합니다.

[이웃 집계](../../src/ai_backend/rebalancing/neighborhood.py)는 시민 제안용 300m 이내 운영 지점 중 가까운 3곳을 먼저 고릅니다. 이후 대여·반납이 가능한지 판정하며, 역방향은 자신을 선택한 모든 출발지의 30분 전망을 합산합니다. 좌표가 빠진 운영 지점은 기준판 보완이 필요합니다. 센터 확보율은 관할 운영 지점 중 재고 확인 비율입니다. 부족·과잉 합계에는 행동을 보류했어도 재고와 기준이 유효한 지점을 포함합니다. 신경망의 센터 평균에는 활성 지점만 포함합니다.

**56열은 연결 검증용입니다.** 별도 진단 배열 `recent_counts`와 `recent_valid`는 10·30·60분 순서로 대여·반납을 담고 `window_valid`는 양방향이 유효한 창을 표시합니다. 최근 실적만 누락되면 정책을 유지합니다. 이웃과 최근 실적은 56열에 합치지 않습니다.

- 현재 회차의 120분 예측이 있을 때만 세 번째 구간을 사용합니다. 이때 나이는 0, 잔여 비율은 1입니다. API의 부분 갱신 응답에는 30·60분만 제공합니다. 순재고는 음수를 허용하며 과다 위험은 거치대 수 초과분으로 계산합니다. 서울·대전 모두 거치율 400% 이상이면 긴급 수거 대상으로 표시합니다.
- 모의 차량 현황은 관측 마감, API는 센터 현황 시각을 사용합니다. 미수신·10분 이상 경과 시 보류합니다. 정상 수신된 차량 0대는 유효하고 적재 분모가 0이면 비율만 무효입니다.
- 학습 시 수량은 log1p를 먼저 적용합니다. 연속값은 유효한 학습일 표본으로만 표준화하고, 결측은 변환 후 0으로 채웁니다. 비트와 사인·코사인은 그대로 둡니다. 열별 유효 수·평균·척도와 순서·변환·마스크를 저장합니다. 유효 표본이 없는 열은 연결 시험에 한해 평균 0·척도 1로 둡니다.

차량 관측은 직전 확정 경로를 사용하며, 전체 경로를 확인한 경우에만 미기재 잔량을 0으로 봅니다. 공휴일은 `holidays`에 KST 날짜 목록으로 전달합니다. 기본값은 빈 목록입니다. 월 예산과 개인 누계, 미래 반납이나 시민 성향·실제 수락 결과는 입력에 포함하지 않습니다.

[행동](../../src/ai_backend/rebalancing/joint_policy.py)은 지점당 정수 한 개입니다. E는 미지급·대여 100P·대여 200P·반납 100P·반납 200P를 0~4로 선택하고 차량은 FieldOps에 맡깁니다. F는 `3 × 마일리지 번호 + 차량 번호`로 0~14 중 하나를 선택합니다. 차량 번호 0·1·2는 각각 개입률 0·50·100%입니다. 재고가 목표와 같거나 트럭 근무 외 시간에는 F에서 0·3·6·9·12만 허용합니다. 서울은 07시부터 22시 직전까지 근무하고, 대전은 모의 24시간 배차를 유지합니다. 개입 수량은 목표까지 차이에 비율을 곱해 올림하고, 배치 목표는 하한~적정, 수거 목표는 적정~상한으로 제한합니다.

그날 없는 지점, 운영 중지, 필수 정보 누락은 `active=False`로 보존하며 `inactive_reason`으로 구분합니다. 이때 0만 허용하고 정책 결과에서 빼므로 별도의 차량 개입 지시를 보내지 않습니다. 수용량 0은 오류입니다. 다음 예시는 이미 생성한 엔진에서 허용된 행동과 ID 연결을 확인합니다.

```python
import numpy as np
from ai_backend.rebalancing.observations import encode_observation
from ai_backend.rebalancing.joint_policy import ActionSpace, BatchedPolicy

obs = engine.observe()
city = encode_observation(obs)
space = ActionSpace.JOINT
mask = space.masks(city)  # F는 15N, E는 5N
actions = space.decode(city, np.zeros(len(city.active), dtype=np.int64))

# 예시 점수는 모두 동점이므로 각 지점의 가장 작은 허용 행동을 선택한다.
policy = BatchedPolicy(lambda x: np.zeros((len(x), space.width)), space=space, batch_size=128)
assert policy.decide(obs) == actions
result = engine.step(actions)
```

점수 함수는 각 행을 독립적으로 계산하고 유한한 값으로 채운 [묶음 크기, 행동 수] 배열을 반환해야 합니다. 모든 묶음의 점수 계산과 행동 검사가 끝난 뒤 한 번만 배차합니다.

## Gymnasium 환경

[RebalancingEnv](../../src/ai_backend/rebalancing/gym_env.py)는 KST 자정부터 한 번에 서울 전역을 10분씩 진행합니다. Python 3.13을 유지하고 Gymnasium을 uv의 선택 그룹 `rl`로 분리했습니다. 기본 설치에서는 환경 테스트가 건너뛰어지며 CI는 `rl`까지 설치합니다. E와 F 모두 CPU 단일 환경에서 검사할 수 있습니다.

```powershell
uv run --locked --group rl pytest -q tests/rebalancing/test_gym_env.py
```

실제 서울 자료가 있는 PC에서 `MODUTA_DRIVE_ROOT`에 공유 루트를 지정한 뒤 `uv run --locked --group rl python`으로 아래 예제를 실행합니다. 서울 어댑터와 배차에는 프로젝트 기본 의존성도 필요합니다. 예제는 모의 센터 6곳과 과거 평균 예측을 사용합니다. 행동 0으로 환경을 점검하며 학습이나 파일 게시는 수행하지 않습니다.

```python
import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from ai_backend.rebalancing.adapters.seoul import load_seoul_day
from ai_backend.rebalancing.adapters.seoul_average import load_seoul_average
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.gym_env import RebalancingEnv
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.observations import SlotLayout

drive = Path(os.environ["MODUTA_DRIVE_ROOT"])
days = [date(2025, 2, 12)]
data, predictors = {}, {}
for day in days:
    raw = load_seoul_day(drive, day, Path("data/rebalancing_cache"))
    data[day] = replace(raw, initial=mock_network(raw.initial, raw.locations, 6))
    predictors[day] = load_seoul_average(drive, day)

def build(day, seed):
    engine, _ = routed_engine(
        data[day], predictors[day], response=CitizenResponse(seed=seed), mileage_seed=seed
    )
    return engine

layout = SlotLayout.union(d.initial for d in data.values())
env = RebalancingEnv(days, layout, build, space=ActionSpace.JOINT)
obs, info = env.reset(seed=42, options={"day": days[0]})
while True:
    mask = env.action_masks()
    actions = np.zeros(len(obs), dtype=np.int64)
    obs, reward, terminated, truncated, info = env.step(actions)
    if terminated or truncated:
        break

print(info["step"], info["bike_total"], info["total_blocked_actions"])
env.close()
```

- `reset`은 대상 날짜와 실행 시드를 생성 함수에 전달합니다. 날짜를 지정하지 않으면 목록에서 뽑습니다. 매번 차량, 원장, 사건 대기열을 새로 만들고 공휴일은 생성자의 `holidays`로 전달합니다.
- 관측은 합집합 기준 `float32[N, 56]`입니다. E는 `ActionSpace.MILEAGE`, F는 `ActionSpace.JOINT`입니다. `action_masks()`는 현재 행동 선택에 사용합니다. 임의 표본이 마스크를 위반하면 해당 지점만 행동 0으로 바꾸고 `blocked_actions`와 `total_blocked_actions`에 기록합니다. 크기·자료형·번호 범위 오류는 실행 전에 거부합니다.
- 보상은 직전 10분의 서울 점수입니다. `info`에서 `seoul`과 `by_center`의 원지표, 직전 결정에 참여한 `decision_active`, 다음 관측의 `active`와 `inactive` 사유를 구분합니다.
- 144단계 후 `terminated=True`가 되며 다음 날 예측을 읽지 않고 0으로 채운 종료 관측을 반환합니다. `max_steps`를 더 짧게 지정하면 마지막에 `truncated=True`와 다음 상태의 관측을 반환합니다. 이후에는 다시 초기화합니다. 수량 보존 오류는 예외로 전파합니다.
- `policy_spec()`과 `check_policy(spec)`은 고정 크기 정책의 열 순서, 대여소·센터 ID 순서와 행동 구성을 대조합니다.

## 학습 장치

[대시보드 실행 명령](../../AGENTS.md#강화학습-장치-선택)에서 CPU용 `rl` 또는 CUDA용 `rl-cuda`를 선택합니다. `train_mileage`, `train_joint`, `load_policy`, `load_recorded_policy`에는 `device="auto"`, `"cpu"`, `"cuda"`를 전달할 수 있습니다. Python 함수 기본값은 기존 실험을 위해 CPU로 유지하며, 화면에서 학습을 시작할 때는 자동 감지가 기본입니다.

신경망과 PPO 손실은 선택한 장치에서 계산합니다. 환경과 행동 추첨·셔플은 CPU에 유지합니다. 저장한 단계의 `manifest.json`에서 `device`, `device_label`, `spec.torch`를 확인하세요. 기존 코드·입력·설정·스레드 수 검사를 통과하고 PyTorch 버전이 같으면 CPU와 CUDA 빌드를 바꿔 재개할 수 있습니다. 장치가 달라지면 수치 차이가 발생할 수 있습니다. 코드가 바뀌었더라도 저장된 계약이 호환되면 평가할 수 있습니다. 구판 E 3개·F 9개 정책은 재개·추론할 수 없으며, 판본을 확인한 사건 기록만 재생합니다.

## 모델 E 학습

선택 그룹 `rl`에 Gymnasium과 PyTorch가 포함됩니다. Windows와 Linux에서는 CPU용 PyTorch를 설치합니다. [학습 함수](../../src/ai_backend/rebalancing/mileage_training.py)는 마일리지 전용 환경을 받아 [모델 E](../../src/ai_backend/rebalancing/mileage_model.py)와 갱신별 기록을 반환합니다. 파일로 남기려면 [정책 저장과 재개](#정책-저장과-재개)의 `checkpoint`를 지정하세요.

위 Gymnasium 예제에서 `layout`을 만든 다음 아래 코드로 학습합니다. `days`에는 **학습 날짜만** 넣습니다. 선택한 각 날짜를 미지급으로 한 번씩 실행해 활성 지점의 입력 평균·표준편차와 서울 보상의 제곱평균제곱근을 구합니다. 이 준비 단계는 학습 횟수에서 제외합니다. 입력과 예측기를 날짜별로 메모리에 보관하는 예제이므로 처음에는 하루만 사용하세요.

```python
import torch
from ai_backend.rebalancing.mileage_training import train_mileage

torch.set_num_threads(2)
env = RebalancingEnv(days, layout, build, space=ActionSpace.MILEAGE)
try:
    model, reports = train_mileage(env, steps=288, seed=42, on_update=print)
finally:
    env.close()

# 같은 학습일에 엔진 연결과 규칙 배차 위임을 확인한다.
engine, fleet = routed_engine(
    data[days[0]], predictors[days[0]], policy=model,
    response=CitizenResponse(seed=42), mileage_seed=42,
)
for _ in range(144):
    result = engine.step()
    assert all(a.intervention is None for a in result.plan.decision.actions.values())

print(reports[-1].actions, engine.balance.total)
```

- 매 10분마다 활성 지점의 56열 또는 77열 입력을 공통 정책망으로 처리합니다. 해당 지점과 같은 센터에 속한 활성 지점들의 평균 표현을 함께 사용합니다. 행동은 미지급·대여 100P·대여 200P·반납 100P·반납 200P 순서입니다. 학습 중에는 확률에 따라 표본을 뽑고 `model.decide()`는 허용 점수가 가장 높은 행동을 선택합니다.
- 학습 단위는 전역 10분입니다. 서울 전체의 이점 추정값을 사용하고 정책 손실은 지점별 확률비에 PPO 제한을 적용한 뒤 시각별로 평균합니다. 선택지가 하나인 지점은 센터 문맥과 도시 가치에 포함하고 정책 손실·KL·엔트로피에서 제외합니다. 선택할 지점이 없는 시각에도 도시 가치를 학습합니다. `Update.advantages`에서 유효 시각 수, 이점 표준화 전후 통계와 생략 사유를 확인합니다.
- `PPOSettings` 기본값은 288단계 수집, 묶음당 48시각, 5회 반복, 학습률 0.0003, 할인율 0.99, GAE 계수 0.95, 확률비 제한 폭 0.2입니다. `steps`가 수집 크기의 배수가 아니면 마지막 묶음은 남은 단계만 사용합니다.
- `Update.actions`는 활성 지점의 선택 건수입니다. 실제 승인액과 첫 실패 등은 `Update.seoul`에서 확인합니다. `clip_fraction`은 지점별 확률비가 제한 범위를 벗어난 비율입니다. `effective_clip_fraction`은 실제 목적함수가 제한된 비율입니다. `forced_actions`는 전체 행동 중 강제 선택 수입니다. 공동 로그 확률비의 최솟값과 최댓값은 진단에만 사용합니다.
- `PPOSettings(entropy_coef=0.01, target_kl=0.01)`로 탐색 보너스와 KL 제한을 시험할 수 있습니다. 기본값은 각각 0과 `None`입니다. `Update.policy_epochs`는 각 정책 갱신 순회 후 수집 묶음 전체에서 측정한 KL을 담습니다. 전체·트럭 운영 여부별 평균은 시각마다 같은 가중치를, P95·최대·센터별 평균은 유효 지점 표본을 사용합니다. 평균 KL이 설정값을 초과하면 해당 묶음의 남은 순회에서 가치망만 갱신합니다.
- `terminated`는 144단계 정산 후 정상 종료 횟수, `truncated`는 시간 제한으로 마지막 관측의 가치를 반영한 중단 횟수입니다. 하루 도중 수집 묶음만 끝났을 때는 다음 관측의 가치를 반영하고 같은 환경을 이어갑니다.
- 예제의 과거 평균 예측과 모의 센터는 연결 검증용입니다. 정식 비교에서는 날짜별로 고정한 지도학습 예측기를 `build`에 주입하고 학습에서 제외한 날짜를 평가합니다.

## 모델 F 학습

[Gymnasium 예제](#gymnasium-환경)에서 준비한 학습일, 대여소·센터 목록과 차량이 있는 `build`를 사용합니다. 환경에 차량 배차를 연결해야 모델의 개입률이 실제 재고에 영향을 줍니다. E와 F는 각자 새 가중치로 학습합니다. F의 입력 통계를 구하는 준비 실행에서는 행동 0을 사용합니다. 마일리지 미지급과 0% 개입을 요청하되 긴급 작업은 허용합니다.

```python
import torch
from ai_backend.rebalancing.mileage_training import train_joint
from ai_backend.rebalancing.fieldops.workload import TruckWork

torch.set_num_threads(2)
env = RebalancingEnv(days, layout, build, space=ActionSpace.JOINT)
try:
    model_f, reports = train_joint(env, steps=288, seed=42, on_update=print)
finally:
    env.close()

print(reports[-1].actions, reports[-1].truck_work)
engine, fleet = routed_engine(
    data[days[0]], predictors[days[0]], policy=model_f,
    response=CitizenResponse(seed=42), mileage_seed=42,
)
work = TruckWork.total(TruckWork.from_result(engine.step()) for _ in range(144))
print(work)
```

행동 번호는 [공동 행동 계약](#가변-대여소-관측과-공동-행동)의 0~14입니다. 학습 중 허용된 행동을 표본 추출하고 추론 시 허용 점수 최댓값을 선택합니다. 정책망은 같은 센터의 활성 지점 정보를 공유합니다. E와 F는 각각 활성 지점의 정규화 입력 평균에 [도시 통계 25개와 유효성 비트 9개](../../src/ai_backend/rebalancing/city_value.py)를 결합해 시각당 도시 가치 하나를 추정합니다. 가치망 입력은 개발용 90열, 본 학습용 111열입니다. 정책망 입력은 기존 56열과 77열을 유지합니다. 지역과 모델별로 가중치·통계를 따로 저장합니다.

- 고갈률은 재고가 확인된 운영 지점, 부족·과잉 합계는 재고와 권장 범위가 모두 있는 지점을 기준으로 합니다. 대여 가능한 이웃이 없고 후보 중 재고 미확인이 있으면 대체 가능 여부를 미확인으로 기록합니다. 센터별 부족량의 모집단 표준편차는 유효 범위가 있는 센터만 사용합니다.
- 운행 차량 수는 현황이 유효한 센터의 보고값입니다. 즉시 출동 가능한 유휴 차량 수는 제공되지 않습니다. 배치와 수거 잔량의 확인 지점 수를 각각 셉니다. 서울은 22시, 대전은 모의 24시간 근무표의 종료까지 남은 10분 구간을 운영 중에만 셉니다.
- 도시 표준화는 학습일의 시각별 관측을 한 번씩 사용합니다. 분모가 없으면 값을 0으로 채우고 확인 비트를 끕니다. 행동이 하나로 강제된 활성 지점은 센터 문맥과 가치 평균에 남기고, 행동할 지점이 없을 때도 도시 통계와 시간을 사용합니다.

`info["truck_work"]`는 한 시각, `Update.truck_work`는 한 번의 학습 수집 구간을 집계합니다. 정상 자전거의 배치와 수거를 대수로 구분합니다.

| 단계 | 배치 / 수거 | 해석 |
| --- | --- | --- |
| 정책 요청 | `requested_delivery` / `requested_pickup` | 목표와 현재 재고의 차이입니다. 같은 필요량을 10분 후에 다시 요청할 수 있습니다. |
| 신규 배정 | `assigned_delivery` / `assigned_pickup` | FieldOps가 제약을 적용한 뒤 새 방문에 할당한 대수입니다. 이전 방문의 잔량은 제외합니다. |
| 완료 | `completed_delivery` / `completed_pickup` | 해당 구간에 성공한 상하차만 셉니다. 과거 배정의 뒤늦은 완료도 포함합니다. |

긴급 작업이나 이전 회차 작업 때문에 요청이 없는 시각에도 배정·완료가 발생할 수 있습니다. 세 수치의 단순 비율을 작업 성공률로 해석하지 않습니다. 모델 선택용 독립 평가는 후속 단계입니다.

## 정책 저장과 재개

### 업데이트 전후 정책 학습 이어가기

서울 E·F와 대전 E 모두 **마지막 저장을 만든 코드와 같은 판본**에서 이어서 학습하세요. [코드 해시](../../src/ai_backend/rebalancing/version.py)는 `src/ai_backend/rebalancing/` 아래 모든 Python 파일의 경로와 내용을 포함합니다. 서울 실적 조회만 변경해도 대전 실행의 해시가 달라질 수 있습니다. 같은 Git 브랜치나 장치만으로는 호환성을 판단할 수 없습니다.

1. **업데이트 전**에는 기존 환경에서 목표 단계까지 마치는 방법을 권장합니다. 도중에 멈추려면 **저장 후 중단**을 누르고 완료 표시를 기다리세요. 지역, 실행 ID, 저장 단계, 최종 목표, `git rev-parse HEAD` 결과와 미커밋 변경 여부를 기록합니다. 서버를 종료한 뒤 실행 폴더 전체를 별도의 로컬 위치에 보관하세요. 서울은 `data/rebalancing_runs/<run_id>/`, 대전은 `data/regions/daejeon/rebalancing_runs/<run_id>/`입니다.
2. **이미 업데이트했다면** 저장 당시 작업 폴더가 있으면 그곳을 사용하세요. 없다면 당시 커밋을 확인해 별도 작업 폴더에서 복원합니다. 아래 예시는 저장소 루트에서 실행합니다. 폴더 이름은 사용하지 않은 것을 고르세요. 커밋에 포함되지 않았던 학습 코드 변경도 원래대로 복원해야 합니다.

```powershell
$revision = Read-Host '저장 당시 Git 커밋'
git worktree add --detach ../moduta-rl-resume $revision
if ($LASTEXITCODE -ne 0) { throw '이전 작업 폴더 생성 실패' }
Set-Location ../moduta-rl-resume
uv sync --locked --group rl
uv run --no-sync python -c "from ai_backend.rebalancing.version import code_hash; print(code_hash())"
```

3. **판본과 입력을 대조**합니다. CUDA 환경은 해당 커밋에서 지원하는 `rl-cuda` 그룹을 사용하세요. 출력한 해시와 백업한 최신 완료 단계의 `manifest.json` 안 `spec.code_sha256`을 비교합니다. 해당 커밋에 `version.py`가 없으면 그 버전의 체크포인트 검사 절차를 따르세요. 해시가 다르면 재개하지 마세요. 해시가 같으면 백업한 실행 폴더 전체를 이전 작업 폴더의 동일한 상대 위치에 복사하고 기존 입력, 예측기, 모델 C 사용 시 동일 모델과 월별 학습셋을 준비합니다. 기존 명세·체크섬을 수정하거나 새 실행의 단계 폴더와 합치지 마세요.
4. **이전 환경에서 마무리**합니다. 다른 학습을 중지한 상태에서 해당 폴더에서 `uv run --no-sync python -m ai_backend.ui.dashboard`를 실행합니다. Drive를 연결하고 해당 지역의 **강화학습** 탭에서 복원한 ID를 선택하세요. 저장한 단계보다 큰 누적 목표를 입력해 **이어서 학습**을 누릅니다. 예를 들어 288단계 저장 후 1,440단계가 목표라면 1,440을 입력합니다. 마지막 단계의 `COMPLETE`와 화면의 누적 단계, 실행 ID가 일치하는지 확인한 뒤 결과는 그 판본의 기록으로 보존합니다.
5. **이전 환경을 복원할 수 없거나 재개 검사가 실패하면** 기존 기록을 그대로 보존하고 최신 환경의 **새 정책 학습**으로 별도 ID를 만드세요. 새 실행은 0단계부터 시작합니다. 이전 정책을 읽어 추론할 수 있어도 이어서 학습할 수 있다는 보장은 없습니다.

### 체크포인트 생성과 검사

[강화학습 탭 사용법](dashboard.md#서울-강화학습-관리)에서 E·F를 실행할 수 있습니다. 아래 Python 예제도 같은 로컬 폴더를 사용합니다. 화면에서 생성한 실행은 연속된 날짜, 하루 144단계, CPU 스레드 2개와 선택한 예측기를 사용합니다. 서울은 모의 센터 6곳, 대전은 1곳으로 시작합니다. 다른 조건의 Python 실행은 생성 당시의 코드와 설정으로 재개하세요.

프로젝트 루트에서 [Gymnasium 환경](#gymnasium-환경)의 `days`, `layout`, `build`를 준비합니다. 다음 예시는 E를 288단계까지 학습하고 새 환경에서 총 1,440단계까지 이어갑니다. F는 새 실행 ID와 `ActionSpace.JOINT`, `train_joint`를 사용합니다. 입력·예측기·매핑 판본은 실험에 맞게 정하고 외부 함수나 원본이 바뀌면 갱신합니다.

```python
import torch
from ai_backend.rebalancing.mileage_training import train_mileage
from ai_backend.rebalancing.policy_checkpoints import CheckpointRun, load_policy

torch.set_num_threads(2)
run = CheckpointRun(
    run_id="seoul-e-001", input_version="seoul-20250212-v1",
    predictor_version="past-avg-202502", mapping_version="mock-6-v1",
)
with RebalancingEnv(days, layout, build, space=ActionSpace.MILEAGE) as env:
    train_mileage(env, steps=288, seed=42, checkpoint=run)

# 프로세스를 다시 시작했다면 위와 같은 입력, 환경 설정과 run을 준비하고 여기부터 실행합니다.
with RebalancingEnv(days, layout, build, space=ActionSpace.MILEAGE) as env:
    model, reports = train_mileage(env, steps=1440, seed=42, checkpoint=run, resume=True)
    restored = load_policy(run.run_id, env=env)
    env.reset(seed=42)
    np.testing.assert_array_equal(model.predict(env.current), restored.predict(env.current))
```

- `steps`는 누적 목표입니다. 각 PPO 갱신을 저장한 다음 `on_update`를 호출합니다. 중간에 종료하면 마지막으로 저장된 갱신 이후의 수집부터 다시 합니다. 연속 실행과 비교할 때는 두 실행의 갱신 구간을 맞추세요. 예를 들어 기본 288단계 대신 100단계에서 한 번 학습을 끝내면 첫 갱신 크기가 달라집니다.
- `data/rebalancing_runs/<run_id>/step-000000288/`에 정책과 표준화 통계(`policy.pt`), Adam·난수·당일 행동(`resume.pt`), 설정·입력 해시·학습 기록(`manifest.json`), 명세의 SHA-256(`COMPLETE`)을 둡니다. 임시 디렉터리를 완성한 뒤 한 번에 이름을 바꿉니다. 실행 ID마다 한 프로세스만 학습하고 모든 파일을 로컬에 보관합니다.
- 재개할 때는 입력 판본, 학습 날짜별 운행·초기 상태와 센터 배정, 예측값과 예측기 판본, 학습 설정, 시드, 코드 해시, PyTorch 버전과 스레드 수를 대조합니다. 하루 도중에 저장했다면 같은 난수 상태에서 행동과 확정된 차량별 방문 순서를 재생합니다. 시간 초과로 대체 경로를 썼다면 그 결과도 복원합니다. 저장한 단계 다음부터 경로를 새로 계산합니다. 배차 기록이나 관측·센터 연결·행동 마스크가 일치하지 않으면 재개를 중단합니다.
- 추론은 `load_policy(run.run_id, step=288, env=env)`처럼 단계를 지정할 수 있습니다. 생략하면 최신 단계를 읽습니다. 환경을 함께 넘길 때는 학습 슬롯과 관측 열, 행동 형식이 같아야 합니다. 검증용 날짜까지 필요한 공휴일을 미리 설정하세요. 재개 파일은 추론에 쓰지 않습니다.
- **시뮬레이션 검증일에 대여소가 추가된 경우**에도 전체 스냅샷과 평가 대상은 유지합니다. E·F는 학습 목록에 없는 대여소에 마일리지를 제안하지 않고 트럭 배차는 FieldOps 규칙에 맡깁니다. 학습 중 목록 밖의 지점과 추론 중 미등록 센터는 여전히 거부합니다. 서울 API에 입력하는 검증 매핑은 모델의 학습 범위 안에서 준비합니다.
- 확인 명령은 `uv run --locked --group rl pytest -q tests/rebalancing/test_policy_checkpoints.py`입니다.

## 서울 하루 입력과 수량 검증

공유 Drive의 `bike-ai` 폴더를 환경변수 `MODUTA_DRIVE_ROOT`로 지정하고 프로젝트 루트에서 `uv run --locked python`으로 아래 예제를 실행합니다. 최초 실행은 해당 월과 인접 월의 대여 이력을 읽어 로컬 `data/rebalancing_cache/`에 저장합니다.

```python
import os
from datetime import date
from pathlib import Path

from ai_backend.rebalancing.adapters.seoul import load_seoul_day

day = load_seoul_day(
    Path(os.environ["MODUTA_DRIVE_ROOT"]), date(2025, 2, 12), Path("data/rebalancing_cache")
)
print(day.summary())
print(day.issues.get("missing_inventory", ()))
engine = day.engine(radius_m=300)
initial = engine.balance.total
for _ in range(144):
    result = engine.step()
    assert result.balance.total == initial + result.balance.net_inflow
print(engine.snapshot.at, engine.balance)
```

### 입력 진단

- 학습셋과 같은 기준으로 월별 마지막 공개일 다음 날부터 사용할 수 있는 최신 판본을 선택합니다. 서울 입력에서만 숫자 번호의 앞쪽 0을 정리합니다. 기준판·거치대·자정 재고에 중복 번호가 있으면 중단합니다. 당일 이용이 없는 지점도 보존합니다.
- 자정 재고는 `inventory/YYYY-MM.parquet`의 정확히 00:00인 행만 씁니다. 이후 실측값으로 채우지 않습니다. 직전 10·30·60분은 전날 `rental_10min` 파일에서 해당 구간의 모든 칸이 있을 때 합산합니다. 전날부터 이동 중인 서울 내부 운행은 초기 수량에 포함하고 반납만 예약합니다.
- `summary()`의 `assumed_operating`은 거치대 수가 유효하고 `closed_stations`에 없는 지점입니다. 실제 영업 여부는 별도 확인이 필요합니다. `issues`는 사유별 대여소 번호, `excluded`는 제외된 운행 수, `affected_trips`는 입력한 운행 중 미운영·재고 미확인 지점과 연결된 건수입니다. `missing_history_months`에 인접 월이 표시되면 월 경계 이력의 완전성을 확인해야 합니다.
- `load_seoul_day`에 `centers`로 센터별 상태, `assignments`로 대여소 번호와 센터 ID의 매핑을 전달할 수 있습니다. 미지정 지점은 센터 미확인으로 남습니다. 서울 외부로 확인된 번호만 `external_stations`에 지정합니다. 단순 미등록 번호와 잘못된 거래는 제외 사유에 기록합니다.

### 자전거 수량을 세는 방식

매 사건의 증감과 매 10분 경계의 합계를 [수량 검증 코드](../../src/ai_backend/rebalancing/engine/balance.py)에서 대조합니다. 합계가 어긋나면 `ConservationError`로 중단하고 해당 구간의 결과를 확정하지 않습니다.

```text
대여소 재고 + 시민 이동 중 + 트럭 적재 + 센터 보관 + 반납 보류
    = 초기 확인 수량 + 외부 유입 누계 − 외부 유출 누계
```

센터를 넘는 시민 운행은 서울 내부 이동입니다. 외부 도착지는 서울 대여 성공 시 유출, 외부 출발지는 서울의 원래 반납지에 처음 도착할 때 유입으로 셉니다. 대여·반납 실패 시 기본 300m 안의 가장 가까운 가용 지점으로 한 번만 이동합니다. `radius_m=0`은 무상 재탐색만 끕니다. 대여가 끝내 실패하면 반납 사건이 생기지 않습니다. 반납이 끝내 실패하면 자전거는 `engine.held`에 남습니다. 자정에 아직 운행 중인 자전거는 `engine.in_transit`에서 확인합니다.

트럭·센터 수량에는 정상과 고장 자전거를 포함합니다. 미수신 값은 검증 합계에서 제외하고, 정상 자전거 적재량을 모르는 차량 작업은 반영하지 않습니다. 반납 상한 가정과 자료 누락 때문에 수량이 보존돼도 실제 정책 효과나 서울 전수 검증을 의미하지 않습니다.

## 예측기 선택

위 예제의 `day`를 재사용합니다. 두 [예측기](../../src/ai_backend/rebalancing/predictors.py)는 같은 `DemandPredictor`를 구현합니다. 예측기는 대여·반납 예상 건수를 정책에 전달합니다. 예측값 자체를 재고에 더하거나 운행으로 실행하지 않습니다.

```python
from ai_backend.rebalancing.adapters.seoul_average import load_seoul_average
from ai_backend.rebalancing.contracts import Demand, StationForecast
from ai_backend.rebalancing.predictors import FixedDemandPredictor

# 임의의 대여·반납 건수로 정책을 손계산할 때 사용합니다.
example = StationForecast(Demand(1, 2), Demand(0, 3), Demand(4, 1))
fixed = day.engine(predictor=FixedDemandPredictor(example))
print(len(fixed.observe().forecasts))

# 같은 날짜의 과거 평균은 한 번 읽어 여러 시나리오에서 재사용합니다.
average = load_seoul_average(Path(os.environ["MODUTA_DRIVE_ROOT"]), day.initial.at.date())
simulation = day.engine(predictor=average)
short_count = long_count = 0
for _ in range(144):
    forecasts = simulation.step().plan.decision.observation.forecasts
    short_count += len(forecasts)
    long_count += sum(f.last_60m is not None for f in forecasts.values())
print(short_count, long_count)
```

- **가상 예측기**는 지점별로 값을 고정할 수 있습니다. `FixedDemandPredictor(by_station={"102": example})`은 102번만 예측합니다. 기본값을 함께 주면 나머지 적격 대여소는 기본값을 씁니다. 두 예측기 모두 미운영, 재고 미확인, 거치대 수 0인 지점을 건너뜁니다. 재고 0대인 운영 지점은 포함합니다.
- **과거 평균 예측기**는 [서울 입력 모듈](../../src/ai_backend/rebalancing/adapters/seoul_average.py)에서 적용 월 시작 전 최대 56일의 `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet`을 읽습니다. 자정을 넘으면 다음 요일을 조회하되 월말에도 같은 파일을 사용합니다. 다른 날짜를 실행할 때는 해당 날짜로 다시 불러옵니다.
- `past-avg-v2`는 대여소별 10분 칸마다 같은 요일의 대여·반납 평균을 우선합니다. 이 값이 없을 때만 평일(월~금) 또는 주말(토·일) 그룹을 사용하고, 그룹에 관측이 없으면 전체 요일을 사용합니다. 공휴일은 요일대로 분류합니다. 여러 요일은 각 평균에 원래 표본 수를 곱해 합산하고 총 표본 수로 나눕니다. 예를 들어 1일 평균 2건과 3일 평균 4건을 합치면 3.5건입니다.
- 같은 보완 방식을 서울 강화학습, 하루 비교, A~G의 과거 평균 시나리오, [서울 API](../deployment.md#서울-full_plan-로컬-검증)에 사용합니다. 이전 `past-avg-v1`은 같은 요일만 사용했습니다. 버전별 예측 가능 표본이 달라질 수 있어 오차는 같은 지점·시각에서 비교합니다.
- 예를 들어 07:10에는 07:10·07:20·07:30 세 칸을 더해 첫 구간을 만들고, 07:40·07:50·08:00 세 칸을 더해 둘째 구간을 만듭니다. 2시간마다 수행하는 전체 계획은 그다음 여섯 칸의 합도 반환합니다. 대여와 반납은 각각 소수점을 유지합니다.
- 앞 여섯 칸 중 평균이 하나라도 없으면 해당 대여소의 키를 생략합니다. 뒤 여섯 칸만 불완전하면 앞의 두 구간을 유지하고 `last_60m=None`으로 둡니다. 표본이 있는 0건은 유효합니다. 표본이 없는 칸을 다른 지점의 평균이나 0건으로 대체하지 않습니다.

## 예상 재고와 적정 재고

정책은 `engine.observe()`에서 각 대여소의 현재 재고, 30·60분 예상 재고, 유효한 재고 기준과 산출 상태를 읽습니다. [재고 계산 모듈](../../src/ai_backend/rebalancing/engine/inventory.py)은 짝수 시각 정각에 120분 전망까지 사용해 2시간 동안 유지할 기준을 계산합니다. 아래 예제에서는 30분 뒤 1대가 부족할 것으로 예상하지만 현재 재고는 대여·반납이나 차량 작업이 완료될 때까지 2대입니다.

```python
from datetime import datetime, timedelta, timezone

from ai_backend.rebalancing.contracts import (
    Demand, InventoryProjection, InventoryRange, NetworkSnapshot, StationForecast, StationState,
)
from ai_backend.rebalancing.engine import SimulationEngine
from ai_backend.rebalancing.predictors import FixedDemandPredictor

at = datetime(2025, 2, 12, 8, tzinfo=timezone(timedelta(hours=9)))
state = NetworkSnapshot(at, (StationState("102", None, 20, 2, True),))
forecast = StationForecast(Demand(3, 0), Demand(0, 2), Demand(0, 4))
engine = SimulationEngine(state, [], predictor=FixedDemandPredictor(forecast))
obs = engine.observe()
assert obs.projections["102"] == InventoryProjection(-1, 1, 5)
assert obs.ranges["102"] == InventoryRange(5, 10, 15)
assert obs.snapshot.by_station["102"].inventory == 2
engine.step()
assert engine.observe().ranges == obs.ranges
assert engine.observe().projections["102"].after_120m is None
```

- **전망** — 현재 재고에 각 시점까지의 누적 반납량을 더하고 누적 대여량을 뺍니다. 예측한 이용 건수의 음수는 0으로 제한합니다. 소수와 예상 재고의 부호는 그대로 유지합니다. 차량 배정량은 예상 재고에 미리 넣지 않습니다.
- **기준** — `safety_stock`과 `spare_capacity`의 기본값은 각각 2대입니다. [재고 산식](../../RF.md#적정-재고와-배차)으로 산출한 값은 다음 전체 계획 때 교체합니다. 120분 범위가 역전되면 기본적으로 60분, 30분 순으로 단축하고 해당 지점만 만료 시 다시 평가합니다. `shorten_ranges=False`로 단축을 끌 수 있습니다. `operating_ranges(snapshot)`을 주입하면 매 단계 유효한 운영 기준을 `{대여소 번호: InventoryRange}`로 제공할 수 있습니다. 거치대 수를 넘는 기준은 사용하지 않습니다.
- **산출 상태** — `obs.range_status`는 운영 기준 적용(`operating`), 모의 120분 기준 적용(`computed`), 단축 적용(`shortened`), 초기화 불가(`unavailable`), 전체 계획 대기(`waiting_for_plan`), 전체 계획 시 예측 부재(`missing_forecast`), 120분 전망 누락(`missing_120m`), 허용한 구간 모두 최소가 최대보다 큰 경우(`infeasible`)를 구분합니다. 기준이 없으면 `ranges`에서 해당 키를 생략합니다. 현재 전망은 `projections`에서 별도로 확인합니다.
- **시민 실적** — 직전 10·30·60분은 결정 시각 직전까지 성공한 대여·반납만 집계합니다. 전날의 10분 실적부터 시작해 최대 여섯 칸을 유지하며 누락된 방향은 미확인으로 남깁니다. `snapshot.neighbor_10m`은 주변 운영 지점의 직전 10분 합계입니다. 서울의 `neighbor_radius_m` 기본값은 300m이며 반납 재탐색 반경과 독립적으로 바꿀 수 있습니다. 자기 자신을 제외하고, 이웃이 없으면 키를 생략합니다.

## 시민 대여·반납 선택과 마일리지 반응

[환경 개편 09의 시민 반응 설정](../reinforcement/citizen-response.md)을 참고하세요. 학습과 하루 검증의 기본값은 R2입니다. R0에서도 실제로 이용한 지점의 지급 심사는 유지합니다.

[서울 하루 입력](#서울-하루-입력과-수량-검증)의 `day`를 사용합니다. 아래는 대여소 번호를 3으로 나눈 나머지에 따라 100P를 제안하는 동작 검사용 정책입니다. 기본 벤치마크와 기존 지도 화면에는 이 정책을 적용하지 않습니다.

```python
from ai_backend.rebalancing.contracts import Mileage, StationAction
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.evaluation.day import run_day

class Example:
    def decide(self, observation):
        actions = {}
        for station in observation.snapshot.stations:
            group = int(station.station_no) % 3
            if group and station.operating and station.inventory is not None:
                offer = Mileage.RENTAL_100 if group == 1 else Mileage.RETURN_100
                actions[station.station_no] = StationAction(offer)
        return actions

engine = day.engine(policy=Example(), response=CitizenResponse(seed=42, intercept=-1.5))
report = run_day(engine, mock=False)
print(report["citizens"], report["balance_error"])
```

1. 대여 요청 시점과 반납 직전에 각각 인지 여부를 판단합니다. 인지한 시민이 원래 지점을 이용할 수 있으면 기대 적립액을 비교합니다. 원래 지점에서 300m 이내의 가까운 운영 지점 최대 3곳 중 재고 또는 빈자리가 있고 표시액이 더 큰 첫 지점을 제안합니다. 거리가 같으면 대여소 ID 순입니다. `CitizenResponse.quote`로 이용 ID·방향·대여소·시각·기본액에 따른 표시액을 바꿀 수 있습니다.
2. 제안을 받은 시민의 조건부 수락 확률은 `sigmoid(intercept + 추가 포인트/100 - 0.8 × 거리(m)/100)`입니다. 100m 이동에 추가 100P라면 기본값에서 약 21.4%입니다. 지역·원래 대여일·운행 ID·방향·판단 종류·시도 번호·시드가 같으면 동일한 난수를 사용합니다. 거절하면 원래 거래를 시도합니다.
3. 수락하면 원래 사건을 대체합니다. 100m마다 대여 전 보행은 75초, 반납 전 추가 주행은 24초로 가정합니다. 반납 성공 후 보행은 시민 부담에만 더합니다. 이동 시간은 초 단위로 반올림하며 최소 1초입니다. 대여 변경은 예정 반납도 같이 늦추고, 반납 변경은 도착까지 자전거를 운행 중으로 유지합니다. 재고를 예약하지 않으므로 도착할 때 실패할 수 있습니다. 이후에는 모든 정책에 같은 무상 재탐색 규칙을 적용합니다.

`step().choices`로 개별 결정을 확인합니다. 하루 보고서의 `citizens.rental`과 `citizens.return`은 제안·수락·제안 지점 거래 성공(`offers`, `accepted`, `completed`)과 무상 이동(`free_moves`)을 구분합니다. `detour_minutes`는 두 이동의 자정까지 누적 시간이고 `pending`은 자정까지 도착하지 않은 건수입니다. 실제 첫 시도와 무상 재시도는 대여의 `first_rental`·`rental_retry`, 반납의 `first_return`·`retry`로 구분합니다.

## 마일리지 승인과 한도

서울·대전 학습과 하루 검증은 `experiment_limits`로 도시 월 예산 900,000P를 기본 적용합니다. `benchmark --compare-policies`는 `--budget`으로 월 예산을 변경할 수 있고 일괄 검증에는 `--budget`을 반드시 전달합니다. 이 금액은 실험 가정입니다. 아래 표는 공통 엔진을 직접 생성할 때의 기본값입니다.

[월 원장](../reinforcement/monthly-ledger.md)은 지자체 잔액과 개인 누계를 정책 입력이나 행동 제한에 쓰지 않습니다. `mileage.budget`에는 해당 월의 시작·마감 잔액, 누적 소진율과 잔액이 10P 미만이 된 최초 시각을 기록합니다. 배정액이 0P이면 소진율을 계산하지 않습니다. 학습 화면은 직전 구간 마감 잔액을 진단용으로 읽습니다. Gymnasium의 `info`에는 잔액을 넣지 않습니다.

공통 엔진은 대여 시작과 반납 완료가 성공한 시각에 각각 해당 지점의 정책을 확인합니다. 우회하지 않은 이용도 대상이 될 수 있습니다. 제안 수락은 예산을 예약하지 않습니다. 우회 도중 정책이 종료되거나 거래가 실패하면 해당 제안에 비용을 부과하지 않습니다. 재탐색 후 성공한 거래에는 도착지 정책을 적용합니다. 정상 반납 후 실제 이용시간이 5분 이상이면 대여부터 심사합니다. 월 잔액이 각 방향 제안액 전액에 미달하면 해당 건을 제외합니다. 개인 한도는 잔여분까지 부분 승인합니다.

| 설정 | 실험 기본값 | 의미 |
| --- | --- | --- |
| `per_event`, `per_trip` | 300P, 300P | 방향 한 건과 같은 이용의 대여·반납 합계 한도 |
| `daily`, `monthly` | 600P, 6,000P | 개인별 KST 일·월 한도 |
| `city_monthly` | `None` | 모든 센터가 공유하는 월 배정액. 직접 생성 시 `None`은 무제한, 0은 미배정 |
| `allocation_pending` | `False` | 배정 저장 대기 중이면 실제·잠재 금액을 모두 보류 |
| `show_available` | `False` | 월 잔액을 반영한 표시액에 개인 잔여 한도까지 반영할지 선택 |

위의 `day`와 `Example`로 다음처럼 실행합니다. `step().payments`에는 거래별 심사 내역, `step().approved_points`에는 해당 10분의 승인 합계가 남습니다. 하루 보고서에서는 `mileage.approved_points`가 비용이고 `rental`·`return`의 승인 건수에 부분 승인도 포함됩니다. `limited_by`는 일부 또는 전부를 지급하지 못한 원인별 건수입니다.

```python
import json
from ai_backend.rebalancing.engine import MileageLimits, MileageState

limits = MileageLimits(city_monthly=900_000)
engine = day.engine(policy=Example(), response=CitizenResponse(seed=42),
                    mileage_limits=limits, mileage_seed=42)
report = run_day(engine, mock=False)
print(report["mileage"])

# 개별 이용 이력은 로컬에만 보관합니다. 실행별로 새 경로를 사용합니다.
path = Path("data") / f"mileage-{day.initial.at.date()}-example.json"
with path.open("x", encoding="utf-8") as file:
    json.dump(engine.mileage_state.to_dict(), file)
opening = MileageState.from_dict(json.loads(path.read_text(encoding="utf-8")))
```

다음 날 입력을 만든 뒤 `next_day.engine(policy=Example(), response=CitizenResponse(seed=42), mileage_limits=limits, mileage_seed=42, mileage_opening=opening)`으로 이어갑니다. 지급 원장의 기준 시각은 새 실행 시작과 같아야 합니다. 자정에는 일 누적, 매월 1일 자정에는 월 누적도 초기화합니다. 이용 ID와 방향별 승인 기록은 유지합니다. 이 파일의 복원 범위는 지급 원장입니다. 자전거와 차량 상태는 하루 입력에서 따로 준비합니다.

개인 자료가 있다면 `rider_ids={이용ID: 가명ID}`로 전날 출발분을 포함한 모든 운행의 이용자를 지정하고, `MileageState(day.initial.at, monthly=월누적액, city_spent=지역월집행액)`에 가명별 잔액 사용분을 넣습니다. 복원 시 누적액에 없는 이용자는 0P에서 시작합니다. 이용자 매핑을 생략하면 시드와 이용 ID로 가상 계정 5만 개 중 하나를 선택합니다. 시작 이력을 생략하면 전날까지 가능한 월 누적액을 100P 단위 균등분포로 합성합니다. 보고서의 `mileage.assumptions`에 한도, 합성 여부, 시드와 시작 월 누적 분포를 기록합니다. 실제 따릉이 지급 규칙이나 이용자 분포를 추정한 값은 아닙니다.

## FieldOps 전체 계획과 부분 갱신

[작업량 계획](../../src/ai_backend/rebalancing/fieldops/planning.py)은 엔진이 확정한 전역 결정 한 건을 읽고 대여소별로 유지할 방문, 취소할 방문 ID와 추가 배정할 수량을 센터별로 반환합니다. 짝수 정각에는 새 재고 기준과 10분 목표를 한 번에 적용합니다. 사이 11회에는 기존 기준을 사용해 최신 재고와 목표를 대조합니다.

```python
from ai_backend.rebalancing.fieldops import plan_work

# 센터별로 나누기 전에 전역 결정 전체를 한 번 전달합니다.
decision = engine.plan().decision
work = plan_work(decision)
print(work.period, work.full_plan, len(work.unassigned_stations))
for center, stations in work.by_center.items():
    print(center, sum(s.add_delivery for s in stations), sum(s.add_pickup for s in stations))
```

- **입력** — 센터와 대여소의 소속 관계가 필요합니다. 센터가 없는 지점은 `unassigned_stations`에 남습니다. `visits`에는 완료분을 뺀 `Visit` 목록을, `damaged`에는 대여소별 고장 회수 대상 총수를 전달합니다. 관측의 배치·수거 잔량이 있으면 방문 합계와 일치해야 합니다. 중복 ID, 관할 불일치와 잔량 불일치는 오류로 처리합니다.
- **목표** — `goals` 생략 시 이번 행동의 개입률로 목표를 계산합니다. 예를 들어 현재 3대, 적정 10대, 50%면 4대를 올려 목표는 7대입니다. 별도로 확정한 `TruckGoal`을 전달하면 목표를 다시 계산하지 않습니다. 미수신·만료·다른 2시간 구간의 목표는 규칙 배차에 맡깁니다. 0%는 일반 작업 중단이며 완전 고갈·포화가 우선합니다. 유효한 재고 기준이 없으면 정상 자전거 작업을 새로 만들지 않습니다.
- **잔량** — 목표 7대인 지점에 시민이 반납해 현재 4대라면 배치 필요량은 3대입니다. 기존 배치 4대 중 2대가 작업 중이면 해당 2대를 유지하고 나머지 2대는 1대로 줄입니다. 시민의 예상 반납량은 차감하지 않습니다. 방향이 바뀌면 반대 작업이 끝날 때까지 신규 배정을 보류하고, 미착수 반대 작업은 해제합니다. 도착 임박 방문은 유효한 작업 사이에서 먼저 유지합니다.
- **결과** — `need`는 현재 필요량과 판단 근거, `retained`는 수량 조정 후 방문, `cancelled`는 취소 ID입니다. `add_delivery`, `add_pickup`, `add_damaged`가 추가 배정 대상입니다. 정상 작업을 취소해도 같은 방문의 고장 회수는 유지합니다. 운영 중지 지점은 방문에서 제외합니다.

[배차 비교](../reinforcement/routing-comparison.md)에서 서울·대전의 긴급 수거 기준은 모두 거치율 400% 이상입니다. `dispatch.fieldops_checks`는 매 점검의 필요·유지·취소·미배정 대수와 긴급·보류 판단 횟수를 합산합니다. 신규 배정은 `assigned_delivery`·`assigned_pickup`, 완료는 `delivered`·`picked_up`에서 확인합니다.

하루 측정의 모의 배차도 이 계산을 공유합니다. 고정 5분 모의 방문은 다음 결정 시점에 미완료 방문이 없습니다. OR-Tools 실행에서는 이동 중이거나 상하차가 끝나지 않은 방문을 다음 결정에 넘깁니다.

## OR-Tools 차량 배차와 사건

[근무표와 배차 경계](../reinforcement/fieldops.md#환경-개편-11)는 지역에 따라 적용합니다. 서울은 07~16시와 13~22시 두 근무조를 가정합니다. 대전은 24시간 모의 배차입니다. 하루 검증과 차량 벤치마크의 `shifts`, 일괄 비교의 `operations.shifts`에서 근무표, 10분 활성·비활성 회차, 5분 추가 점검, 인수인계 횟수, 복귀 거리(m)와 초과근무(분)를 확인합니다. 배차 가능 회차와 실제 출동 건수는 다릅니다.

```powershell
uv sync --locked --python 3.13
uv run --locked python -m ai_backend.rebalancing.benchmark `
    --date 2025-02-12 --mock-centers 6 --ortools `
    --output data/vehicles-2025-02-12.json
```

`MODUTA_DRIVE_ROOT`가 설정되어 있지 않으면 `--drive-root`로 공유 폴더를 지정합니다. 기존 두 시나리오에 `scenarios.ortools`가 추가됩니다. 세 실행 모두 마일리지 미지급 조건입니다. 합성 권역별 대여소 좌표 평균을 센터로 두고 빈 트럭 한 대가 출발합니다. 서울 입력에는 실제 고장·차량·센터 이력이 없어 고장 수량은 0으로 시작합니다.

| 설정 | 기본값과 적용 범위 |
| --- | --- |
| 차량 적재 | 정상과 고장 합계 15대 이하. 정상 적재량에서만 배치하고, 회수한 고장차는 소속 센터에 복귀하면 하차합니다. 정상 적재는 복귀 후에도 유지합니다. |
| 거리와 시간 | 두 좌표의 직선거리 × 1.3을 미터로 반올림합니다. 시속 20km로 계산한 이동 시간을 초로 올림하고 대당 상하차 60초를 적용합니다. 이전 조건과 비교할 때는 `service_seconds=30`을 지정합니다. 도로 경로·교통량은 반영하지 않습니다. |
| 방문 후보 | 기본 5대씩 분할하고 차량별 잔여 적재량에 맞춰 더 작게 나눕니다. 센터당 우선 후보 36건에 기존 방문과 출발 가능한 후보를 보완합니다. |
| 계획 주기 | 짝수 정각에 전체 계획을 만들고 중간 회차에는 다음 3개 방문을 조정합니다. 2~4개로 설정할 수 있습니다. 기존 후속 방문은 적재 가능한 순서까지만 유지합니다. |
| 방문 보호 | 첫 상하차 성공 뒤에는 잔량을 보호합니다. 그 전에는 직선 500m 이내인 첫 방문도 필요가 사라지면 취소합니다. `fleet.skip(truck_id, station_no, at)` 호출 시 해당 차량의 재배정만 30분간 제한합니다. |
| 탐색 | 센터별 2시간 이내 복귀 경로를 탐색합니다. 병렬 최소 비용 삽입과 탐욕적 개선을 사용하며 해 5개, 전체 100ms·부분 50ms를 한도로 둡니다. 미배정 비용은 대당 긴급 1천만·고장 100만·일반 10만, 기존 방문 제외 시 500을 더합니다. 이동거리와 최장 방문 수 비용도 반영합니다. |

속도·작업 시간·탐색 한도·비용은 팀 비교용 가정입니다. [RoutingSettings](../../src/ai_backend/rebalancing/fieldops/routing.py)와 [VehicleFleet](../../src/ai_backend/rebalancing/fieldops/vehicles.py)를 이용하면 다른 조건으로 실행할 수 있습니다. 차량별 초기 위치와 정상·고장 적재량, 소속 센터 좌표, 대여소 좌표를 지정하고 센터 합계와 일치시킵니다. `engine = data.engine(predictor=average, vehicles=fleet)`으로 연결하고 `engine.step()`을 호출합니다. 실행마다 새 차량과 배차 객체를 생성합니다.

**결과 해석**

- `centers`는 회차별 처리 시간, 탐색 예산 초과 여부, 기존 방문 유지 여부, 미배정 대수를 담습니다. 시간이 초과되어 해가 없거나 탐색이 실패한 경우 해당 센터의 유효한 기존 계획을 유지합니다. 같은 미배정량이 다음 회차에도 나타날 수 있습니다.
- `events`는 한 대씩 작업 완료·실패, 이동 취소와 복귀를 기록합니다. `completed_visits`는 잔량을 모두 마친 방문 수입니다. 같은 대여소가 여러 번 포함될 수 있습니다.
- `travel_and_handling.distance_m`는 구간이 끝날 때까지 실제로 이동한 모의 거리입니다. 취소 전 이동·빈 차·복귀는 일부 구간이 겹치므로 각각을 총거리에 더하지 않습니다. `vehicles`에는 다음 자정 기준 미완료 수량과 이동 중인 구간의 누적 거리를 남깁니다.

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

**현재 모의 규칙과 한계** — 거치대 수 이상이면 추가 반납이나 순증 배치를 막고 기존 초과 재고는 보존합니다. 수동 완료 사건은 센터 합계로 검사합니다. `vehicles`를 연결하면 차량별 적재도 검사하고 수동 등록은 차단합니다.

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

## 서울 A~G 일괄 검증

[강화학습 탭](dashboard.md#서울-강화학습-관리)에서 같은 학습일·시드·단계로 E와 F를 저장한 다음 프로젝트 루트에서 실행합니다. 아래 실행 ID, 모델 경로, 날짜, 예산은 예시입니다. `--model-c`에는 120분 모델 C의 실행 폴더를 지정합니다. 피처는 기본적으로 Drive의 `training_sets`에서 읽으며 로컬 사본을 쓰려면 `--datasets data/training_sets`를 추가합니다.

```powershell
uv run --locked --group rl python -m ai_backend.rebalancing.experiments `
  --drive-root "$drive" `
  --model-c "$drive/models/horizon-120m-v2/lightgbm/run-20261218-135932-cfbfb477" `
  --policy-e smoke16-1218-E --policy-f smoke16-1218-F `
  --dates 2025-07-02 --seeds 42 --budget 900000
```

- `--dates`는 검증일, `--seeds`는 시민 반응 시드입니다. 각 옵션 뒤에 공백으로 구분해 여러 값을 지정합니다. 여러 학습 시드는 `--policy-e e1 e2 e3 --policy-f f1 f2 f3`처럼 같은 시드끼리 순서를 맞춥니다. 실행별 최신 저장 단계를 읽고 날짜 × 학습 시드 × 시민 시드 전부를 비교합니다.
- 모델 C를 정책 학습에 사용하면 모델 C의 학습·검증·튜닝에 쓴 마지막 월 이후에 정책 학습을 시작하세요. 일괄 검증일은 정책 학습 기간과 모델 C의 마지막 사용 월이 모두 지난 뒤로 잡습니다. 독립 시험에는 모델 C의 검증 또는 튜닝 월 기록이 있어야 합니다.
- `--test-days`에 검증일 이후의 미사용 날짜를 지정합니다. 검증과 예약 시험에 필요한 모든 월의 학습셋과 평소 이용량 파일을 미리 준비하세요. 검증 단계에서는 예약 월의 입력 판본만 기록하고 시험일의 정책을 실행하지 않습니다. 검증 시점의 입력 판본이 없는 과거 기록은 새로 검증해야 합니다.
- 일반 학습, 하루 검증, 일괄 검증과 벤치마크는 입력 접근 직전에 사용일을 기록합니다. 같은 날의 일반 실험은 반복할 수 있지만 이미 사용한 날을 최종 시험에 쓸 수 없습니다. [독립 시험 실행 및 날짜 기록](dashboard.md#두-지도-비교와-시연-판정)을 확인하세요.
- 모델 C는 [고정 입력 목록](../../src/ai_backend/rebalancing/evaluation/supervised.py)에 있는 피처로 학습하세요. 정책에 따라 달라지는 모의 당일 최근 이용량 같은 열은 사용할 수 없습니다.
- 매일 자정의 재고로 시작하며 날짜 간 차량 위치나 지급 원장을 이월하지 않습니다. `--budget`은 서울 전체 월 배정액(P)입니다. 각 독립일의 시작 집행액은 전날까지의 경과 일수에 비례합니다. 시민 시드는 개인 식별자 대체와 행동 추첨에 공통 적용합니다. 차량은 합성 센터 6곳에 한 대씩 둡니다. A에는 차량이 없습니다.
- [실험표](../../RF.md#3-실험-ag)에서 한 조건만 바뀌는 여섯 쌍을 비교합니다. 대여와 반납의 첫 실패율은 각각 전체 실패 수를 전체 시도 수로 나눕니다. 재탐색 성공률 분모는 실제 재탐색 시도 수입니다. 시도가 없으면 JSON은 `null`, 터미널은 ‘산출 불가’로 표시합니다.
- 완료된 결과는 로컬 `data/rebalancing_experiments/<실행 ID>/`에서 확인합니다. `summary.json`에는 판정, 날짜별·시드별 집계, 시드 간 차이 범위, 정책별 학습 명세와 체크섬이 있습니다. `YYYY-MM-DD_<학습 시드>_<시민 시드>.json`에는 공통 입력 해시, 7개 실행의 적용률, 지점·센터·자치구별 실패율, 재탐색 성공, 승인액, 우회·주행과 미배정·취소, F에서 악화된 위치가 있습니다. 미배정은 점검마다 남은 작업 수량의 합으로, 같은 작업이 반복될 수 있습니다. 취소는 재배차나 마감으로 배정에서 사라진 방문 ID 수입니다. 같은 ID의 수량 축소나 차량 인계는 수정으로 기록합니다.
- 판정과 채택을 구분합니다. F가 E보다 첫 실패 건수가 적고 대여·반납 실패율과 총 주행거리가 늘지 않으며 각 실험일의 월 잔여 예산을 지켜야 합니다. 한 지점이라도 어느 한 방향의 실패율 또는 건수가 늘면 상세 검토를 남깁니다. 검증을 통과해도 자동으로 운영 모델을 교체하지 않습니다.

## 확장과 검증

`contracts/`와 `engine/`은 Python 표준 라이브러리만 사용합니다. 실제 모델과 Drive는 어댑터에서 연결하고, 강화학습과 평가에서는 동일한 엔진을 사용합니다. 학습 중에는 지도 렌더링이 필요 없습니다.

[계약 테스트](../../tests/rebalancing/test_contracts.py)는 가짜 구현체를 연결해 호출 흐름을 확인합니다. 합성 대여소 3,000곳은 가변 규모를 확인하기 위한 테스트 사례입니다. 실제 서울 전역의 데이터 확보율과 하루 실행 성능은 별도로 측정해야 합니다.

```powershell
uv run --locked pytest -q tests/rebalancing tests/test_seoul_simulation.py tests/test_simulation_workspace.py
```
