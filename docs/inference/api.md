# 추론 서버 API 명세서

[문서 목차](../README.md)

백엔드와 맞출 v1 계약 검토본입니다. 6개 예시는 develop `95a8ebaa`의 요청·응답 검증기와 대조했습니다. 운영 추론과 인증은 별도 검증 대상입니다. [기능 및 책임](../requirements/ai-service.md) · [호출과 배포 구조](architecture.md)

## 독립형 정책 연동 제안

**운영 협의 전** · 기존 v1은 `rlAvailable`과 예측·트럭 목표의 결합을 검사한다. 결과를 분리하는 [v2 구현](#독립형-정책-v2-구현-및-연동-확인)은 별도 서버에서 합성 입력으로 검증했다. 기존 요청 본문에 임의 필드를 추가하거나 성공의 의미를 바꾸지 않는다. [파트별 책임](../requirements/ai-service.md#독립형-정책의-책임-범위)과 [배포 시험](architecture.md#독립형-배포-제안)을 함께 검토한다.

### 한 요청과 세 결과

지자체당 10분마다 한 번 호출한다. 적용 시각 t의 입력 마감은 t−2분으로 제안한다. 08:30 회차에는 08:28 미만에 발생하고 확인된 값만 사용한다. 마감 이후 도착한 사건은 다음 회차에 반영한다. 시도당 30초, v1과 같은 일시 오류에 한해 한 번 재시도한다. `requestId`·`policySeq`·본문·기준 시각·모델 판본을 유지한다. 동일 키의 다른 본문을 거절하고 만료·순번 역전 응답은 발행하지 않는다.

| 결과 | 독립 입력과 출력 | 입력 부족 또는 장애 |
|---|---|---|
| 수요예측 | 지역별 지도학습 모델의 실시간 피처로 구간 수요와 재고 전망을 반환한다. | 예측 불가와 관측 0을 구분한다. 예측만 실패해도 유효한 E0-A는 평가할 수 있어야 한다. |
| 마일리지 | 정상 재고·거치대, 10·30·60분 시민 실적과 창별 유효성, 시각·달력·위치·이웃으로 [24열](../models/reinforcement.md#e0-a-입력-계약)을 만든다. 지점별 방향과 금액을 제안한다. | 모델 장애 시 규칙 C의 입력이 유효하면 규칙으로 대체한다. 조건 미충족 시 해당 제안을 보류한다. 트럭 현황만 누락된 경우 지급 판단은 유지한다. |
| 트럭 | 적용 월 전 과거 평균, 재고 기준과 기배정 잔량·차량 상태를 쓴다. 규칙 배차가 기본이며 T는 개입률만 결정한다. | T 실패 시 유효한 규칙으로 복귀한다. 센터 현황 누락·만료로 계산할 수 없으면 해당 범위 신규 배정을 보류한다. |

두 계획 유형 모두 결과마다 지점 ID·유효 여부·사유·사용한 정책과 판본·적용 및 만료 시각을 따로 전달하는 안이다. 대여소 배열 위치로 결합하지 않는다. 유효한 미지급, 트럭 0% 개입, 규칙 위임(`intervention=None`), 미수신을 구분한다. 호출 순서를 바꾸어도 결합 전 결과가 같아야 한다. 한 요청의 재처리로 배차나 지급을 반복하지 않는다.

### 적용 월과 작업 경계

**v2.1 연동 변경** · URL은 `/api/v2/tenants/{tenantId}/predict`를 유지한다. Prediction은 예산을 보내지 않는다. OpenAPI에서 최상위 `budget`은 이전 요청 호환용 선택 항목(`deprecated`)이다. 어떤 형식이든 검증·재시도 비교 전에 버린다. 그 외 정의되지 않은 항목은 422로 거절한다. 그 외 입력 변경은 기존 충돌 검사를 거친다.

`mileage.value.rentalMileage`와 `returnMileage`는 지급 후보 금액이다. 응답에서 `displayRentalMileage`, `displayReturnMileage`, `budgetVersion`, `budgetStatus`를 삭제했다. 기존 소비자는 필수 필드 검사를 갱신하고 제안액을 그대로 표시하지 않아야 한다. Mileage가 적용 월·배정 상태와 잔액을 확인해 시민 표시액을 정하고 반납 후 개인·운행 한도와 지급 조건을 심사한다. 예산이 확인되지 않으면 표시·지급을 보류하고 전월 잔액을 재사용하지 않는다. 소진 후에도 [잠재액 심사](../simulation/rebalancing.md#지자체-월-예산)용 원 제안을 보존한다.

[지자체 월 예산](../simulation/rebalancing.md#지자체-월-예산)의 신규 지역 추정식은 다음 달 배정에 사용할 잠재 지급액을 구한다. 이 값만으로 현재 승인 가능한 잔액을 알 수 없다. 모의 실행은 월별 배정표에 원장 변동을 반영한다. 예산 유무는 AI 제안과 규칙 C 대체 여부에 영향을 주지 않는다.

직전 확정 작업의 잔량과 상태는 트럭 판단용이다. 작업이 없다는 유효 응답과 현황 누락을 구분한다. E0-A는 배정·ETA·작업 상태를 읽지 않는다. 현재 2대에서 5대 배송 중 2대만 QR 성공했다면 확인 재고 4대, 트럭 쪽 잔량 3대다. 같은 스캔 재확인으로 중복 가산하지 않는다.

### 통합 시험

| 시험 | 확인할 결과와 증빙 |
|---|---|
| 두 요청 및 부분 성공 | `FULL_PLAN`과 `TRUCK_TARGETS` 각각에서 예측·정책·규칙 목표 유효성을 분리한다. 예측이 비어도 E0-A를 독립 판정하고 마일리지를 보류해도 배차 규칙은 별도 검사한다. v1 공동 정책 예시와 검증기는 기존 판본으로 회귀 검사한다. |
| 누락·만료·경계 | 실측 제로와 누락, 작업 0과 현황 미수신, 예산 소진과 예산 미수신, 월초·월말, 정확히 마감 시각인 사건을 대조한다. 마감 뒤 QR·거래와 신규 배차가 이전 회차에 섞이지 않아야 한다. 미수신 범위에서 임의 지급·취소 0건을 확인한다. |
| 종단 대조 | [지급과 배차](../requirements/ai-service.md#독립형-정책의-책임-범위)의 제안, 저장, 이벤트, 자격 심사, 승인·거절, 차량별 성공 수량과 최신 재고를 비교한다. 중복 요청·늦은 응답·미확정 스캔 재확인으로 생긴 중복 승인·중복 재고 반영은 0건이어야 한다. |
| 판본·보안·복구 | 지역·모델 종류·입력 열 순서·정규화·행동표·센터 매핑·체크섬 불일치를 거절한다. 교차 지역·인증 실패·시간 초과·무효 응답·순번 역전에서 잘못된 저장과 발행이 없어야 한다. 이전 호환 묶음 복귀 후 동일 표본을 다시 확인한다. |

이하 기존 v1 요청·응답 예시는 기존 검증기로 확인한다.

## 요청과 응답 계약

**Prediction → AI 추론 서버 · v1.0 연동 검토본 · 2026-12-24**
[기능 명세서](../requirements/ai-service.md#예측과-재배치의-책임-범위) · [OpenAPI JSON](openapi.json) · [요청·응답 6쌍](examples.json)

| 항목 | 계약 |
|---|---|
| 호출 | `POST /api/v1/tenants/{tenantId}/predict` |
| 내부 서비스 | `ai-inference.ai:8000` 배포 예정. 외부 공개 없음 |
| 지역 | 서울 `001`, 대전 `002`. 선행 0을 보존하는 문자열 |
| 요청·응답 | `Content-Type: application/json`, UTF-8, camelCase. 별도 `data` 래퍼 없음 |
| 호출 단위 | 지자체별 한 회차 전체. 대여소·센터 ID로 결합 |
| 대기 | 시도당 30초. 네트워크 오류·시간 초과·500·503만 동일 요청으로 1회 재시도 |
| 버전 기준 | `feat/rl-environment-simulator` · `99c6252e`의 FastAPI 요청·응답 검증기 |

**구현 범위**　`ai_backend.api.main:app`은 계약 확인용이다. 모델 미등록 상태에서 정상 요청을 보내면 200과 전 지점 미지원 결과가 온다. 서울은 별도 실행 경로 `ai_backend.api.seoul`에서 지정한 날짜·테넌트·모델을 사용한다. 대전 공동 정책 F는 현재 `TenantModels`에서 제한한다. 운영용 두 지역 모델 로딩, ID 변환, 인증은 추가 구현과 통합 검증이 필요하다. 아래 정상 결과는 계약 시험용 예시다.

### 1. 백엔드팀 확인 요청에 대한 답변

| 항목 | v1 연동 권장안 | 구현·협의 상태 |
|---|---|---|
| 대여소 원본 번호 | 서울은 대여소명 앞의 대여소 번호 `101`, 대전은 타슈 원본 번호 `ST0003` 형식. 서울 원천 API의 별도 `stationId`와 구분한다. | 원본 번호는 기준정보 CSV의 `sourceStationId`다. 운영 요청에는 서비스 `stationId`를 유지하는 안이다. |
| 변경 시각 | 담당 센터 변경 때도 `changedAt`이 갱신되고 변경 기준판을 보관하면 하나로 충분하다. | 과거 소속을 복원해야 하는데 기준판이 없다면 센터 변경 이력을 별도로 협의한다. |
| 담당 센터 없음 | 해당 대여소를 요청에서 제외하고 건수·사유를 기록한다. 빈 문자열, null, 임의 센터를 보내지 않는다. | 현재 필수다. 누락·잘못된 소속은 전체 422다. |
| 수동 회수 차량 | `manualRecoveryTruckCount`는 v1에서 보내지 않는다. `activeTruckCount`는 업무 중 차량 총수이며 수동 회수 차량을 따로 빼지 않는다. | 추가 필드는 422다. 자동 배차 가능 대수가 따로 필요할 때 확장한다. |
| 서울 긴급 수거 | 정상 재고가 실제 거치대 수의 4배 이상이면 긴급 수거 대상이다. | 400% 이상으로 결정. JSON 변경 없음. 시뮬레이터의 기존 250% 설정 변경 및 FieldOps 대조 필요 |
| 미래 현황 | 정책 관측 마감까지 확인된 현황을 우선 사용한다. 해당 값이 없거나 편성 시각이 기준보다 늦다면 그 센터만 `operationsAvailable=false`로 보낸다. | 미래 `snapshotAt`을 그대로 보내면 전체 422다. 시각을 임의로 앞당기지 않는다. |
| 인증 | 서비스·토큰·지자체 헤더를 사용한다. 지자체별로 발급한 별도 비밀 토큰을 검증하는 안이다. | 현재 헤더 검사 미구현. 인증 실패 401, 인증된 범위와 경로 불일치 403은 도입 예정이며 합의가 필요하다. |
| 재시도 | 최초 포함 최대 두 번. `requestId`, `policySeq`, 본문과 기준 시각을 유지한다. | 로컬 호출 대역에 반영된 기준이다. 실제 Prediction에서도 적용한다. |

#### 인증과 대여소 기준정보 · 운영 합의안

| 헤더 | 값 |
|---|---|
| `X-Internal-Service` | `prediction` |
| `X-Tenant-ID` | 해당 지역 문자열 ID |
| `X-Internal-Token` | 해당 호출 서비스와 지자체에 발급한 비밀값. 예제·로그에 실제 값 기록 금지 |

`prediction.region-001`과 같은 이름은 자격을 조회하는 식별자로 사용한다. 토큰은 서비스명과 지역명으로 만들지 않는다. 토큰 누락·불일치는 401, 인증된 서비스의 권한과 헤더·경로가 다르면 403으로 제안한다. 현재 경로와 **본문**의 `tenantId` 불일치는 422다. 인증 도입 후에도 이 입력 검사는 별도로 유지하는 안이다.

대여소 기준정보는 `stations/{tenantId}/{YYYY-MM-DD}.csv`에 최초 및 변경 시 전체 기준판을 올리는 방식으로 제안한다. 최소 매핑 열은 `stationId,sourceStationId,centerId,changedAt`이다. 운영 여부·거치대 수·좌표 및 폐쇄 지점 표기는 기준정보 담당자와 확정한다. 같은 날 여러 번 바뀌면 변경 순서를 복원할 수 있게 판본을 보존한다. **예측 JSON에는 `stationId`와 `centerId`를 보내고, `sourceStationId`와 `changedAt`은 CSV에만 둔다.** 현재 모델은 요청의 `stationId`를 그대로 사용한다. 매핑 연결 전 모의 시험은 모델에 등록된 대여소·센터 쌍을 사용한다.

### 2. 요청 생성

#### 2.1 회차와 공통 규칙

- 별도 표기가 없으면 필수다. `null 허용`도 키는 보내야 한다. 정의하지 않은 필드를 추가하지 않는다.
- ID는 양끝에 공백이 없는 비어 있지 않은 문자열이다. 수량과 순번은 0 이상 정수, 플래그는 JSON 불리언이다. 숫자나 불리언을 문자열로 보내지 않는다.
- 시각은 초를 포함한 한국 시각으로 보낸다. 예를 들어 `2027-01-09T08:10:00+09:00`이다. 관측 시각은 기준 시각보다 늦을 수 없다. 도착 예정 시각은 미래일 수 있다.

| 필드 | 형식 | 의미 |
|---|---|---|
| `requestId` | ID | 한 논리 요청의 추적 키. 재시도 시 유지 |
| `tenantId` | ID | 경로와 동일한 지자체 |
| `policySeq` | 정수 | Prediction이 지자체별로 증가시키는 정책 순번. 서버가 과거 순번을 저장·검사하지는 않는다. |
| `baseTime` | 시각 | 10분 경계. 초·소수초는 0 |
| `planType` | 문자열 | `FULL_PLAN` 또는 `TRUCK_TARGETS` |
| `stations` | 배열 | 재고를 확보한 대여소. 빈 배열은 형식상 허용한다. |
| `centers` | 배열 | 센터 1개 이상. 모든 최상위 대여소의 소속을 포함한다. |

`FULL_PLAN`은 자정부터 2시간 간격 또는 계획 복구 시 사용한다. `TRUCK_TARGETS`는 기존 기준을 이용한 10분 갱신이다. 전체 계획 생성이 짝수 정각 밖에서도 허용되는 이유는 복구 때문이다.

#### 2.2 대여소 `stations[]`

| 필드 | 형식 | 전송 기준 |
|---|---|---|
| `stationId`, `centerId` | ID | 대여소 ID는 최상위 대여소 목록에서 유일해야 한다. 여러 대여소가 같은 센터에 속할 수 있으며 해당 센터는 최상위 센터 목록에 한 번만 등록한다. |
| `operating` | 불리언 | 운영 여부. 운영 중단과 재고 0대를 구분한다. |
| `snapshotAt` | 시각 | 정상 재고를 실제 관측한 시각 |
| `capacity` | 양의 정수 | 거치대 수 |
| `normalInventory` | 정수 | 대여 가능한 정상 자전거 수. 0과 거치대 수 초과를 허용한다. |
| `rentals`, `returns` | 각각 길이 3인 배열 | 직전 [10분, 30분, 60분] **누적** 대여·반납 건수. 원소는 정수 또는 null. 확인된 값은 감소할 수 없다. |

**예시**　08:30 적용을 위해 08:28에 관측했다면 최근 10분은 08:18 이상 08:28 미만, 30분은 07:58부터, 60분은 07:28부터 같은 마감까지다. `[0,null,8]`은 유효하고 `[4,null,3]`은 422다. 재고 자체를 모르면 최상위 배열에서 해당 지점을 제외한다. 과거 계획과 미완료 작업에는 남아 있어도 된다.

**운영 전 확인**　2분 선행 수집은 운영 목표다. 현재 검증기는 `snapshotAt ≤ baseTime`을 검사하고 정확히 2분 차이를 강제하지 않는다. 대여소 시각에는 센터와 같은 10분 만료 검사가 없다. 오래된 재고 제외 기준과 관측 마감 이후의 거래 처리 방식을 Prediction과 맞춘다.

#### 2.3 센터 `centers[]`와 API-FOP-40 변환

| 계획 유형 | `operationsAvailable` | 센터에 넣을 키 |
|---|---|---|
| FULL_PLAN | false | `centerId`, `operationsAvailable`만 |
| FULL_PLAN | true | 위 두 키와 아래 현황 전체 |
| TRUCK_TARGETS | false | `centerId`, `operationsAvailable`, `currentPlan`만 |
| TRUCK_TARGETS | true | 두 공통 키, 현황 전체, `currentPlan` |

현황 미수신 시 제외할 키에 null이나 0을 넣으면 422다. 반대로 **확인된 차량 0대**는 true와 실제 수치를 보낸다. `baseTime − 10분 < snapshotAt ≤ baseTime`인 센터만 공동 정책에 사용한다. 정확히 10분 전은 오래된 현황으로 본다. 편성 확정 시각과 현황 관측 시각이 다르면 별도 현황 시각 제공 여부를 확인한다.

| FieldOps 제공값 | AI 현황 필드 | 형식과 의미 |
|---|---|---|
| `statusAt` | `snapshotAt` | 시각. 의미와 관측 마감 일치 전제 |
| `planVersion` | `planVersion` | 정수. 현장 편성 버전으로 AI의 계획 ID와 구분 |
| `workingTruckCount` | `activeTruckCount` | 정수. 업무 중 총대수이며 보유 최대 대수가 아님 |
| `normalLoad` | `normalLoad` | 정수. 정상 적재 합계 |
| `brokenLoad` | `damagedLoad` | 정수. 고장 적재 합계 |
| `freeCapacity` | `freeCapacity` | 정수. 수동 회수 예정량을 반영한 남은 공간. 추가 차감 금지 |
| `stations` | `stations` | 미완료 작업 배열. 비어 있을 수 있다. |

각 `centers[].stations[]`는 다음 여섯 키를 모두 보낸다. 작업이 없다고 확인한 운영 지점은 잔량 0으로 포함한다. 누락된 지점은 작업 유무를 알 수 없으므로 정책에서 제외될 수 있다.

| FieldOps 제공값 | AI 작업 필드 | 형식 |
|---|---|---|
| `stationId` | `stationId` | ID |
| `remainingDeployQty` | `pendingDeliveryQty` | 정수. 미완료 배치량 |
| `remainingCollectQty` | `pendingPickupQty` | 정수. 미완료 수거량 |
| `isWorking` | `inProgress` | 불리언. 작업 중 |
| `isArrivalProtected` | `arrivalProtected` | 불리언. 도착 임박 보호 |
| `nextEtaAt` | `nextEta` | 시각 또는 null. 예정이 없거나 계산 불가 |

#### 2.4 갱신 전용 `centers[].currentPlan`

직전 전체 계획 응답에서 **아래 필드만** 가져온다. 센터 객체 전체를 복사하면 추가 키 때문에 422가 발생할 수 있다.

| 필드 | 내용 |
|---|---|
| `planId` | 동일 센터의 전체 계획 ID |
| `validFrom`, `validUntil` | 시작 포함, 종료 제외. 종료는 시작 직후의 다음 짝수 정각이다. 08:30 복구도 10:00 만료 |
| `stations[]` | 한 곳 이상. 각 행은 `stationId`, `minInventory`, `targetInventory`, `maxInventory` 네 키만 사용 |

지점별 기준은 0 ≤ 최소 ≤ 목표 ≤ 최대다. 현재 재고가 들어온 지점은 최대 ≤ `capacity`도 검사한다. 한 배열 안의 중복 지점 또는 배열 사이의 소속 불일치는 거절한다. 현재 유효한 계획이 없는 센터에 빈 계획을 만들어 보내지 않는다.

### 3. 응답 적용

| 경로 | 형식과 해석 |
|---|---|
| 최상위 `requestId`, `tenantId`, `policySeq`, `baseTime`, `planType` | 요청과 모두 일치해야 한다. |
| `policyId`, `policyUntil` | 정책 결과 ID, `baseTime + 10분` 만료 시각. ID를 UUID로 한정하지 않는다. |
| `forecastVersion`, `policyVersion` | 각각 예측과 공동 정책의 버전 문자열. 해당 결과를 제공한 지점이 전혀 없으면 null |
| `stations[]` | 요청 지점마다 한 행. `stationId`, `centerId` 유지. 누락·중복·추가 불가 |
| `centers[]` | 결과가 있는 센터만 포함한다. 빈 배열 가능 |
| `stations[].predictionAvailable`, `rlAvailable` | 예측 제공, 공동 정책 제공 여부. 각각 아래 객체가 null이 아닌지와 일치해야 한다. |
| `stations[].predictions` | null 또는 시간별 객체. 전체는 `"30"`, `"60"`, `"120"`, 갱신은 `"30"`, `"60"`만 |
| 각 시간의 `rental`, `return`, `inventory` | 누적 예상 대여·반납량과 예상 재고. 소수 허용. 누적량은 음수·감소 불가. 재고는 `normalInventory − rental + return`이며 음수 가능 |
| `stations[].mileage` | null 또는 `rentalMileageEnabled`, `rentalMileage`, `returnMileageEnabled`, `returnMileage`. 방향별 금액은 0~300 정수 P, 0이면 false, 양수면 true. 정책 F의 기본 출력은 방향별 0·100·200P다. |

| 예측 가능 | 정책 가능 | Prediction의 처리 |
|---|---|---|
| false | false | 두 객체 모두 null. 0대·0P로 대체하지 않는다. |
| true | false | 예측은 저장한다. 전체 계획의 재고 기준은 따로 확인한다. 마일리지와 트럭 목표는 미제공이다. |
| true | true | 마일리지 객체와 센터별 트럭 목표가 모두 필요하다. 0P와 NONE도 유효한 결과다. |
| false | true | 계약 위반. 적용하지 않는다. |

#### 센터별 결과

- **전체 계획**은 `centerId, planId, validFrom, validUntil, stations`를 반환한다. 각 행은 기존 계획의 네 가지 재고 기준 필드만 있거나, 여기에 `truckAction, truckTargetInventory, recommendedQty`가 전부 붙는다. 예측이 가능해도 유효한 범위를 만들지 못하면 기준이 없을 수 있다.
- **중간 갱신**은 `centerId, planId, stations`를 반환한다. 각 지점은 `stationId, truckAction, truckTargetInventory`만 제공한다. 기존 계획 ID와 일치해야 한다. 현재 정책을 적용하는 모든 지점이 대상이다.
- 각 센터 결과의 지점 배열은 비어 있을 수 없다. 모든 트럭 행동 행의 지점 집합은 `rlAvailable=true`인 지점 집합과 일치한다. 명시적 NONE과 결과 누락을 구분한다.

| `truckAction` | `truckTargetInventory` | 최초 `recommendedQty` |
|---|---|---|
| DELIVERY | 현재보다 크고 최소 이상·목표 이하 | 트럭 목표 − 현재 |
| PICKUP | 현재보다 작고 목표 이상·최대 이하 | 현재 − 트럭 목표 |
| NONE | null | 0 |

**FieldOps 전달안**　`minInventory/targetInventory/maxInventory`를 `minStock/optimalStock/maxStock`으로, `truckAction`을 `direction`으로, `truckTargetInventory`를 `truckTargetStock`으로, `policyVersion`을 `policyModelVersion`으로 변환한다. 방향 열거값과 만료 필드명은 이벤트 명세와 최종 대조한다. 내부 개입률을 별도 필드로 보내지 않는다.

#### 서울 FieldOps 긴급 수거 판정

운영 중인 대여소에서 유효한 재고 기준과 최신 정상 재고를 확인한 뒤 FieldOps가 판정한다. 예측 요청과 같은 필드명으로 표현하면 `normalInventory >= 4 * capacity`다. 거치율을 반올림하지 않는다. 실재고 또는 거치대 수가 미확인되거나 거치대 수가 0이면 판정을 보류한다.

| 실제 거치대 수 | 정상 재고 | 거치율 | 처리 |
|---:|---:|---:|---|
| 20 | 79 | 395% | 일반 수거 검토 |
| 20 | 80 | 400% | 긴급 수거 |
| 20 | 81 | 405% | 긴급 수거 |

Prediction은 관측한 재고와 실제 거치대 수를 그대로 보낸다. `capacity`를 4배로 바꾸거나 긴급 여부 필드를 추가하지 않는다. 예상 재고·권장 최댓값은 판정에 쓰지 않는다. `PICKUP`은 수거 방향을 나타내며 긴급 여부는 현장에서 다시 판단한다.

### 4. 연속 호출 예시

아래는 동일 센터의 시험 데이터다. 08:00의 기준을 08:10 요청에 재사용한다. 계약 시험은 재고 관측 시각과 기준 시각이 같다. 2분 선행 관측은 별도 운영 시험으로 확인한다.

#### 08:00 전체 계획 요청

```json
{
  "requestId": "001-20270109-0800",
  "tenantId": "001",
  "policySeq": 42,
  "baseTime": "2027-01-09T08:00:00+09:00",
  "planType": "FULL_PLAN",
  "stations": [
    {
      "stationId": "101",
      "centerId": "C01",
      "operating": true,
      "snapshotAt": "2027-01-09T08:00:00+09:00",
      "capacity": 20,
      "normalInventory": 2,
      "rentals": [5, 9, 14],
      "returns": [1, 3, 8]
    }
  ],
  "centers": [
    {
      "centerId": "C01",
      "operationsAvailable": true,
      "snapshotAt": "2027-01-09T07:59:50+09:00",
      "planVersion": 87,
      "activeTruckCount": 2,
      "normalLoad": 8,
      "damagedLoad": 2,
      "freeCapacity": 20,
      "stations": [
        {
          "stationId": "101",
          "pendingDeliveryQty": 0,
          "pendingPickupQty": 0,
          "inProgress": false,
          "arrivalProtected": false,
          "nextEta": null
        }
      ]
    }
  ]
}
```

#### 08:00 전체 계획 응답 · 200

```json
{
  "requestId": "001-20270109-0800",
  "tenantId": "001",
  "policySeq": 42,
  "baseTime": "2027-01-09T08:00:00+09:00",
  "planType": "FULL_PLAN",
  "policyId": "P001-20270109-0800",
  "policyVersion": "rl-v1",
  "forecastVersion": "seoul-ml-v1",
  "policyUntil": "2027-01-09T08:10:00+09:00",
  "stations": [
    {
      "stationId": "101",
      "centerId": "C01",
      "predictionAvailable": true,
      "rlAvailable": true,
      "predictions": {
        "30": { "rental": 6, "return": 3, "inventory": -1 },
        "60": { "rental": 9, "return": 8, "inventory": 1 },
        "120": { "rental": 14, "return": 17, "inventory": 5 }
      },
      "mileage": {
        "rentalMileageEnabled": false,
        "rentalMileage": 0,
        "returnMileageEnabled": true,
        "returnMileage": 100
      }
    }
  ],
  "centers": [
    {
      "centerId": "C01",
      "planId": "C01-20270109-0800",
      "validFrom": "2027-01-09T08:00:00+09:00",
      "validUntil": "2027-01-09T10:00:00+09:00",
      "stations": [
        {
          "stationId": "101",
          "minInventory": 5,
          "targetInventory": 10,
          "maxInventory": 15,
          "truckAction": "DELIVERY",
          "truckTargetInventory": 6,
          "recommendedQty": 4
        }
      ]
    }
  ]
}
```

#### 08:10 중간 갱신 요청

```json
{
  "requestId": "001-20270109-0810",
  "tenantId": "001",
  "policySeq": 43,
  "baseTime": "2027-01-09T08:10:00+09:00",
  "planType": "TRUCK_TARGETS",
  "stations": [
    {
      "stationId": "101",
      "centerId": "C01",
      "operating": true,
      "snapshotAt": "2027-01-09T08:10:00+09:00",
      "capacity": 20,
      "normalInventory": 4,
      "rentals": [0, 6, 12],
      "returns": [2, 5, 9]
    }
  ],
  "centers": [
    {
      "centerId": "C01",
      "operationsAvailable": true,
      "snapshotAt": "2027-01-09T08:09:55+09:00",
      "planVersion": 88,
      "activeTruckCount": 2,
      "normalLoad": 8,
      "damagedLoad": 2,
      "freeCapacity": 20,
      "stations": [
        {
          "stationId": "101",
          "pendingDeliveryQty": 4,
          "pendingPickupQty": 0,
          "inProgress": false,
          "arrivalProtected": false,
          "nextEta": "2027-01-09T08:26:00+09:00"
        }
      ],
      "currentPlan": {
        "planId": "C01-20270109-0800",
        "validFrom": "2027-01-09T08:00:00+09:00",
        "validUntil": "2027-01-09T10:00:00+09:00",
        "stations": [
          {
            "stationId": "101",
            "minInventory": 5,
            "targetInventory": 10,
            "maxInventory": 15
          }
        ]
      }
    }
  ]
}
```

#### 08:10 중간 갱신 응답 · 200

```json
{
  "requestId": "001-20270109-0810",
  "tenantId": "001",
  "policySeq": 43,
  "baseTime": "2027-01-09T08:10:00+09:00",
  "planType": "TRUCK_TARGETS",
  "policyId": "P001-20270109-0810",
  "policyVersion": "rl-v1",
  "forecastVersion": "seoul-ml-v1",
  "policyUntil": "2027-01-09T08:20:00+09:00",
  "stations": [
    {
      "stationId": "101",
      "centerId": "C01",
      "predictionAvailable": true,
      "rlAvailable": true,
      "predictions": {
        "30": { "rental": 5, "return": 3, "inventory": 2 },
        "60": { "rental": 9, "return": 8, "inventory": 3 }
      },
      "mileage": {
        "rentalMileageEnabled": false,
        "rentalMileage": 0,
        "returnMileageEnabled": true,
        "returnMileage": 100
      }
    }
  ],
  "centers": [
    {
      "centerId": "C01",
      "planId": "C01-20270109-0800",
      "stations": [
        {
          "stationId": "101",
          "truckAction": "DELIVERY",
          "truckTargetInventory": 7
        }
      ]
    }
  ]
}
```

현재 재고 4대에 목표가 7대이므로 차이는 3대다. 이미 배치 잔량이 4대이므로 추가 배치는 0대다. 기존 작업을 줄이거나 유지하는 판단은 FieldOps가 한다.

### 5. 오류와 재시도

| HTTP | 오류 코드 | 대표 조건 | 재시도 |
|---|---|---|---|
| 400 | `INVALID_JSON` | JSON 구문 오류, 읽을 수 없는 본문 | 없음 |
| 401·403 | 인증 도입 후 확정 | 미인증 또는 권한 불일치 | 없음 |
| 422 | `INVALID_REQUEST` | 경로·본문 불일치, 필수값 누락, 추가 필드, 중복, 미래 관측, 만료된 기준 | 없음 |
| 500 | `INFERENCE_ERROR` | 추론 예외 또는 AI 내부 응답 검사 실패 | 한 번 |
| 503 | `SERVICE_UNAVAILABLE` | 일시적 추론 불가 | 한 번 |
| 응답 없음 | 네트워크 오류·시간 초과 | 시도당 30초 | 한 번 |
| 200이나 의미·형식 위반 | 호출자가 탐지 | 회차·지점·계획 불일치, 필드 누락 등 | 없음, 저장·발행 보류 |

경로 `002`에 본문 `tenantId="001"`을 보낸 경우의 현행 422 예시다. 오류 객체의 `requestId`와 `field`는 확인할 수 없으면 null이다. 오류 메시지 문구를 분기 키로 사용하지 않는다.

```json
{
  "requestId": "001-20270109-0800",
  "code": "INVALID_REQUEST",
  "message": "경로와 본문의 지자체 ID가 다릅니다.",
  "field": "tenantId",
  "retryable": false
}
```

**저장 전 검사 순서**

1. HTTP 상태와 본문 형식, 회차 식별값, 지점·센터 소속을 대조한다.
2. 중간 갱신은 현재 저장된 계획과 요청에 사용한 계획이 같은지 확인한다. 뒤 회차가 시작됐거나 저장 시각이 `policyUntil` 이상이면 이전 결과를 적용하지 않는다.
3. 지원 여부, 누적량·재고 계산과 목표 무결성을 확인한다. 서버의 재고 계산 허용 오차는 절댓값 `1e-8`이다.
4. 동일 지역·회차의 중복 저장과 발행을 막는다. 늦거나 무효인 응답으로 기존 작업을 지우지 않는다. 미수신 시 규칙 배차로 전환하는 세부 조건은 FieldOps와 합의한다.

### 6. 시험 자료 사용법

동봉한 `examples.json`에서 원하는 항목의 **request 값만** POST한다. response는 모의 응답 검증에 사용한다. 기본 서버가 이 값을 고정 반환하지 않는다. OpenAPI는 현행 서버에서 추출해 정상 요청·응답 예시를 추가했다. 필드 사이의 조건은 위 표와 함께 적용한다.

| 키 | 시험 목적 |
|---|---|
| `full` | 전체 계획·음수 전망·초기 권장량 |
| `targets` | 기존 기준 재사용, 120분 미노출 |
| `missing` | 현황 미수신 시 예측과 재고 기준만 제공 |
| `none` | 명시적 NONE과 null 목표 |
| `partial` | 동일 회차의 지원·미지원 지점 공존 |
| `recovery` | 중간에 전체 계획 복구, 다음 짝수 정각에 종료 |

코드 대조 위치는 `src/ai_backend/api/`의 `main.py`, `prediction_input.py`, `prediction_output.py`, `full_plan.py`, `seoul.py`, `probe.py`다. 이 문서와 OpenAPI에는 운영용 인증 정보나 실제 사용자 데이터가 포함되지 않는다.

## 독립형 정책 v2 구현 및 연동 확인

E0-A의 공휴일 여부는 한국 시각 `baseTime`이 속한 연도의 배포 달력으로 계산한다. 학습 당시 달력은 저장한 기준 응답을 재현할 때만 쓴다. 운영 연도가 없으면 준비 상태에 `calendar`가 누락으로 표시된다. 이때 E0-A 호출을 생략하고 규칙 C 입력이 유효하면 C로 대체하며, 그렇지 않으면 마일리지 제안을 보류한다. 예측과 트럭 판단은 각각의 입력으로 계속 처리한다.

기존 v1 예시와 분리한다. [v2 OpenAPI](openapi-v2.json)와 [요청·응답 다섯 쌍](examples-v2.json)은 합성 계약 테스트가 검증한다. 고정 시각을 쓰는 시험 자료이므로 운영 서버에 그대로 재전송하면 유효 시간 검사에서 거절된다. 실제 Prediction과의 계약 합의와 실서버 인수는 별도로 확인한다.

- `POST /api/v2/tenants/{tenantId}/predict`에 Bearer 인증을 사용한다. 서울은 문자열 `001`, 대전은 `002`다. URL과 본문의 ID를 일치시키고 대여소는 `stationId`로 결합한다. 전체 계획은 `FULL_PLAN`, 중간 갱신은 `TRUCK_TARGETS`로 요청한다.
- 08:30 적용 회차의 마감은 08:28이다. 대여소·센터는 각각 `08:18 < snapshotAt ≤ receivedAt < 08:28`이어야 한다. 08:28 정각 수신은 늦은 입력이다. 재고 0대와 미수신을 구분한다. 전산 수신 시각을 관측 시각으로 채우지 않는다.
- 늦게 도착한 요청도 원래 회차의 마감 기준을 적용한다. 대여소 기준일이 요청 마감일보다 늦거나 한 곳이라도 `changedAt ≥ cutoff`이면 409 `BUNDLE_MISMATCH`로 거절한다. 재시도 응답도 캐시에서 반환하기 직전에 회차 만료와 처리 제한 시간을 다시 검사한다.
- 응답의 `bundleVersion`과 지점별 `forecast`, `mileage`, `truck`을 함께 보관한다. 각 결과의 `available`, `reason`, `policy`, `version`, `validFrom`, `validUntil`을 따로 확인한다. 사용할 수 있는 항목만 유효 기간 안에 반영한다. Mileage의 잔액 자료가 누락돼도 AI 산정액은 보존한다. 미지급 결정과 판단 보류를 구분하며 실제 승인은 Mileage가 처리한다.
- 같은 회차 재시도는 요청 ID·순번·본문 전체를 유지한다. 순서 역전·충돌·잘못된 회차는 409다. 후보 묶음 부재나 시간 초과는 503으로 처리하고 만료된 결과를 게시하지 않는다. 30초 제한은 늦은 결과 반환을 막으며 실행 중인 계산을 강제 종료하지 않는다. 재시도 기록은 단일 프로세스 메모리에만 유지되므로 서버 재시작과 다중 인스턴스 간 중복 게시 방지는 호출 측에서도 검증해야 한다.

검증 명령은 `uv run --locked --group rl pytest -q tests/test_independent_api.py tests/test_independent_bundle.py tests/test_independent_api_cpu.py`이다. 이미지와 판본 복구는 [운영 절차](../operations/runbook.md#독립형-v2-추론-서버)를 따른다.
