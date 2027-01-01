# 추론 서버 API 명세서

[문서 목차](../README.md) · [근거 기록 규칙](../README.md#근거-기록-규칙)

이 문서는 **v1** 운영 서버용입니다. Prediction과 서버가 같은 계약을 사용하도록 배포 전에 실행 모드를 확인하세요. 모드를 생략하면 `v1`으로 시작하며 분리 경로를 호출하면 404가 반환됩니다.

| 서버 실행 모드 | Prediction의 POST 경로 |
| --- | --- |
| `--mode v1` (기본값) | `/api/v1/tenants/{tenantId}/predict` |
| `--mode v2` | [통합 v2](openapi-v2.json)의 `/api/v2/tenants/{tenantId}/predict` |
| `--mode split` | 호출 측도 [분리 API 명세](prediction-v2.md)로 전환한 경우에만 `/api/v2/tenants/{tenantId}` 아래 `/forecast`, `/mileage`, `/truck`을 호출합니다. |

[백엔드 Prediction 기능 명세](https://github.com/MoDuTa/backend/blob/2abea69d9f24ae0d4e189f7e0577ab8c5461dfea/docs/prediction/Prediction_기능명세서.md)의 D-PRD-19·25·32와 F-PRD-05·08, [API 명세](https://github.com/MoDuTa/backend/blob/2abea69d9f24ae0d4e189f7e0577ab8c5461dfea/docs/prediction/Prediction_API명세서.md), [이슈 #105 합의](https://github.com/MoDuTa/backend/issues/105#issuecomment-8134654799)를 기준으로 합니다. [기능 및 책임](../requirements/ai-service.md) · [호출과 배포 구조](architecture.md)

## 운영 상태 점검

운영 서버에서만 제공하는 내부 경로입니다. Prediction 인증 헤더는 필요하지 않으며 외부에 공개하지 않습니다. 점검은 모델 추론이나 S3 요청을 실행하지 않습니다.

| 경로 | HTTP | 판단 기준 |
|---|---|---|
| `GET /health` | 200 | 프로세스가 응답하면 `{"status":"ok"}`를 반환합니다. 모델 장애로 프로세스를 재시작하지 않습니다. |
| `GET /ready` | 200 | 서울·대전 모두 준비되면 `ready`, 한 지역만 준비되면 `partial`입니다. |
| `GET /ready` | 503 | 두 지역 모두 준비되지 않으면 `unavailable`입니다. |

예를 들어 08:28에 조회하면 08:30 적용 회차를 점검합니다.

```json
{
  "status": "partial",
  "baseTime": "2027-01-09T08:30:00+09:00",
  "regions": {"seoul": "ready", "daejeon": "stations_unavailable"}
}
```

`regions`는 각 지역의 추론기 미등록(`not_configured`), 유효한 모델 없음(`model_unavailable`), 대여소 기준판 없음(`stations_unavailable`), 준비 완료(`ready`)를 구분합니다. 부분 준비 상태에서도 미준비 지역의 예측 요청은 503입니다. 실제 회차의 피처·예산·운행 현황은 [운영 로그](architecture.md#상태-점검과-운영-로그)에서 확인합니다.

## 서울 독립형 트럭 재고 산정

`[설계결정]` 서울 독립형 통합·분리 API는 과거 평균 전체 계획에 [I02-v1](../simulation/rebalancing.md#서울-독립형-재고-i02)을 적용한다. 120분 예측이 완전하고 최소·최대가 역전된 지점은 절충 범위를 반환한다. 중간 갱신은 유효한 `currentPlan`을 사용한다. 최초 충돌량이 이 요청에 없으므로 T의 충돌 표시는 새 기준을 계산한 회차에서만 켠다. 요청·응답 필드, 서비스 수요예측, 기존 v1 서버 계약은 그대로다.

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

**Prediction → AI 추론 서버 · 운영 계약과 구현 차이**
[기능 명세서](../requirements/ai-service.md#예측과-재배치의-책임-범위) · [OpenAPI JSON](openapi.json) · [요청·응답 6쌍](examples.json)

| 항목 | 계약 |
|---|---|
| 호출 | `POST /api/v1/tenants/{tenantId}/predict` |
| 내부 서비스 | `http://ai-inference.ai.svc.cluster.local:8000`을 배포 설정으로 주입한다. 외부 공개 없음 |
| 지역 | 서울 `001`, 대전 `002`. 선행 0을 보존하는 문자열 |
| 요청·응답 | `Content-Type: application/json`, UTF-8, camelCase. 별도 `data` 래퍼 없음 |
| 호출 단위 | 지자체별 한 회차 전체. 대여소·센터 ID로 결합 |
| 대기 | 시도당 30초. 네트워크 오류·시간 초과·500·503만 동일 요청으로 1회 재시도 |
| 구현 기준 | [운영 진입점](../../src/ai_backend/inference/server.py)의 OpenAPI에 헤더 4개와 401·403을 포함한다. 예시 6쌍은 JSON 본문이며 40자 저장 제한은 별도 확인 대상이다. |

**구현 범위**　[서버 실행 경로](architecture.md#서버-실행-경로)에 따라 모델 미등록 시 계약 확인용 앱은 200과 전 지점 미지원 결과를, 운영 진입점은 인증·권한 확인 후 503을 반환한다. 두 지역의 패키지 복원, ID 변환, [피처 구성](architecture.md#실시간-지도학습-피처), [수요 예측](architecture.md#서울대전-수요-예측), [E0-A 제안](architecture.md#e0-a-마일리지-추론)과 [규칙 트럭 목표](architecture.md#규칙-기반-트럭-목표)의 [통합 응답](architecture.md#통합-응답과-유효기간)을 합성 자료로 검증했다. 현재 마일리지에는 예산 잔액을 반영한 표시액을 사용한다. 외부 자료 자동 공급, 표시액 합의 및 실제 S3·Prediction 통합 검증은 남아 있다. 아래 정상 결과는 계약 시험용 예시다.

### 1. 운영 요청과 입력 기준

| 항목 | v1 운영 기준 | 구현·협의 상태 |
|---|---|---|
| 대여소 원본 번호 | 서울은 대여소명 앞의 대여소 번호 `101`, 대전은 타슈 원본 번호 `ST0003` 형식. 서울 원천 API의 별도 `stationId`와 구분한다. | 기준정보 CSV의 `stationNo`에 공개 자료 번호를 기록한다. API-ITG-11의 `sourceStationId`(예: `ST-4`)는 별도의 원천 고정 번호다. |
| 변경 시각 | 대여소 변경 적용 시각은 `changedAt` 하나만 둔다. | 센터 배정 시각은 별도로 받지 않는다. 센터나 번호만 바뀌어도 기준판을 갱신한다. |
| 담당 센터 없음 | 해당 대여소를 요청에서 제외하고 건수·사유를 기록한다. 빈 문자열, null, 임의 센터를 보내지 않는다. | 현재 필수다. 누락·잘못된 소속은 전체 422다. |
| 수동 회수 차량 | `manualRecoveryTruckCount`는 v1에서 보내지 않는다. `activeTruckCount`는 업무 중 차량 총수이며 수동 회수 차량을 따로 빼지 않는다. | 추가 필드는 422다. 자동 배차 가능 대수가 따로 필요할 때 확장한다. |
| 서울·대전 긴급 수거 | 정상 재고가 실제 거치대 수의 4배 이상이면 긴급 수거 대상이다. | 400% 이상으로 결정. JSON 변경 없음. 두 지역의 시뮬레이터·FieldOps 경계값 대조 필요 |
| 미래 현황 | T−2분에 조회한 현황을 사용한다. 해당 값이 없거나 실제 조회 시각이 기준보다 늦다면 그 센터만 `operationsAvailable=false`로 보낸다. | 미래 `snapshotAt`을 그대로 보내면 전체 422다. 시각을 임의로 앞당기지 않는다. |
| 인증 | Prediction이 지자체별 AI 전용 토큰과 내부 호출 헤더를 보낸다. | 운영 진입점에서 검사한다. 계약 확인용 앱과 서울 지정일 검증은 로컬 전용이다. |
| 재시도 | 최초 포함 최대 두 번. `X-Request-ID`, `requestId`, `policySeq`, 본문과 기준 시각을 유지한다. | Prediction이 담당한다. AI 서버는 내부에서 같은 요청을 반복하지 않는다. |

#### 내부 호출 인증

| 헤더 | 값 |
|---|---|
| `X-Internal-Service` | `prediction` |
| `X-Tenant-ID` | 해당 지역 문자열 ID |
| `X-Internal-Token` | 해당 호출 서비스와 지자체에 발급한 비밀값. 예제·로그에 실제 값 기록 금지 |
| `X-Request-ID` | 요청 추적 번호. 같은 회차 재시도에서 유지한다. |

[운영 인증기](../../src/ai_backend/inference/auth.py)는 JSON을 읽기 전에 아래 순서로 검사한다. 네 헤더를 각각 하나씩 보낸다. 빈 값·중복·쉼표로 합쳐진 값은 허용하지 않는다.

1. `prediction`과 `X-Tenant-ID`로 AI 전용 자격을 선택한다. 예를 들어 `prediction.region-001`은 서울 자격을 가리킨다. 서비스 또는 지자체 식별 실패, 토큰 누락·불일치는 401이다. 백엔드 내부 토큰, 해시 문자열이나 Bearer 형식으로 대체하지 않는다.
2. 인증된 지자체와 URL의 `tenantId`가 다르면 403이다. 예를 들어 서울 자격과 헤더를 유지하고 대전 URL을 호출하면 403이다. 헤더까지 대전으로 바꾸고 서울 토큰을 보내면 자격 자체가 맞지 않아 401이다.
3. `X-Request-ID` 누락·중복은 422다. 추적 번호와 본문 `requestId`의 동일성은 강제하지 않는다. 인증·권한 통과 후 경로와 **본문**의 지자체 불일치도 기존 422를 유지한다.

인증 실패 응답은 본문을 읽지 않으므로 `requestId`와 `field`가 null이고 `retryable=false`다. [서버 설정](architecture.md#서버-실행-경로)에 원문 토큰을 넣지 않는다.

#### 대여소 기준판과 번호 변환

Prediction이 `stations/{tenantId}/{YYYY-MM-DD}.csv`에 최초 및 사본 변경일의 전체 기준판을 게시한다. 폐쇄 지점도 포함한다. 합의한 열은 `stationId,stationNo,centerId,changedAt`이며 `stationName,latitude,longitude,capacity,operating`은 백엔드 제안 열이다.

- 서비스 키는 `(tenantId, stationId)`다. 학습용 번호는 `stationNo` 문자열로 변환한다. 센터도 해당 지역의 검증된 매핑을 사용한다. 응답은 요청의 서비스 ID를 유지한다. CSV의 `stationNo`와 `changedAt`을 10분 JSON에 추가하지 않는다.
- 미확인 번호·센터는 CSV에 빈 칸으로 남긴다. 담당 센터가 없는 지점은 Prediction이 요청에서 뺀다. 번호 변환에 실패한 지점은 두 지원 플래그를 false로 반환한다. 비어 있지 않은 요청 전체를 변환할 수 없으면 운영 서버가 503을 반환한다.
- 파일 선택 기준은 KST `baseTime`이다. 제안 설정은 03:00 게시, 03:50 마감, 04:00 적용이다. 03:50 회차는 전날까지, 04:00 회차는 당일까지 게시된 최신 기준판을 쓴다. 03:58에 호출해도 04:00 회차 기준이다. 마감을 넘기면 다음 날에 반영하고 지난 날짜 파일을 덮어쓰지 않는다.
- 담당 센터가 바뀌었거나 한 센터라도 유효한 계획이 없으면 지자체 전체를 `FULL_PLAN`으로 요청한다. 지점과 센터 작업 목록은 같은 현황에서 구성한다. 구판의 소속으로 요청을 바꾸지 않는다.

[기준판 로더](../../src/ai_backend/inference/stations.py)는 UTF-8 CSV와 BOM을 지원한다. 헤더 순서는 자유이며 추가 열을 보존한다. 선택 열 `tenantId`가 있다면 모든 행이 경로와 일치해야 한다. `changedAt`은 ISO 8601 시각을 사용하고, 오프셋 생략 시 KST로 해석한다. 아래 서울 예시는 서비스 ID의 앞자리 0을 유지한다.

```csv
stationId,stationNo,centerId,changedAt
0007,0101,north,2027-01-09T02:00:00+09:00
0008,,north,2027-01-09T02:00:00+09:00
```

- [ID 변환기](../../src/ai_backend/inference/station_mapping.py)는 서울 학습 자료와 같이 `0101`을 `101`로 변환한다. 대전의 `ST0003`은 그대로 쓴다. 대전의 시점별 `model_station_id`는 [별도 피처](../data/daejeon.md)이며 CSV 번호로 임의 생성하지 않는다.
- 같은 서비스 ID가 두 번 나오면 기준판을 거부한다. 정규화 후 여러 지점이 같은 공개 번호를 가리키면 그 지점들만 미지원으로 처리한다. 번호 형식 오류, 빈 번호·센터, 아직 적용되지 않은 행, 소속 불일치, 센터 대응 실패도 미지원이다. 기존 계획에 명시된 센터가 새 기준판과 충돌하는 `TRUCK_TARGETS`는 503으로 보류한다. Prediction은 센터 변경 시 처음부터 `FULL_PLAN`을 보내야 한다.
- 재고, 미완료 작업, 기존 재고 기준을 같은 표로 변환하고 응답의 지점·센터·작업 대상은 서비스 ID로 복원한다. `planId`는 그대로 유지한다. [두 지역 왕복 검사](../../tests/test_inference_stations.py)와 기존 응답 검증기를 함께 사용한다.

#### 독립형 정책과 v1의 호환 조건

`feat/rl-independent-environment`의 `58182564`에서 확인한 v2는 재사용할 구현 후보다. Prediction에는 기존 v1 주소와 응답을 유지한다. 내부 계산 결과를 그대로 v2 JSON으로 보내지 않는다.

| 차이 | 운영 처리 또는 배포 전 결정 |
|---|---|
| 인증·시각 | v2는 Bearer와 `receivedAt < T−2분`을 사용한다. v1은 내부 헤더와 T−2분의 실제 조회를 사용한다. 수신 시각을 꾸며 v2 검사를 통과시키지 않는다. |
| 기준판 | v2 로더는 행별 `tenantId`와 `sourceStationId`를 요구한다. 운영 v1은 S3 지역 경로와 `stationNo`를 사용하고 변환 시 지역을 검사한다. |
| 월 예산 | v1에는 예산 필드가 없다. E0-A 후보는 지자체 월 한도·잔액과 시점 검증이 필요하다. AI팀 제안은 Mileage가 지역·적용 월·배정액·승인 가능 잔액·관측 시각·판본을 제공하고 Prediction이 회차별로 고정하는 방식이다. 전달 경로·신선도와 원 제안액·표시액 중 전달할 값은 두 팀과 합의해야 한다. 월초에 전월 잔액을 재사용하지 않는다. 미수신을 0원이나 무제한으로 가정하지 않는다. |
| 부분 성공 | 예측·마일리지·트럭을 독립적으로 계산하더라도 v1은 아래 [지원 조합](#3-응답-적용)만 허용한다. 해당 지점의 마일리지나 트럭 목표 중 하나라도 없으면 두 정책 모두 보류하고 유효한 예측과 허용된 재고 기준은 유지한다. 없는 결과를 0P나 `NONE`으로 만들지 않는다. |
| 배포 조건 | 예산 공급과 지급액 의미, 규칙 트럭 목표의 현장 적용을 검증하기 전에는 E0-A 운영 승인을 보류한다. 마일리지 단독 적용은 별도 계약 변경이 필요하다. |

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
| `baseTime` | 시각 | 정책 적용 시각인 10분 경계. 초·소수초는 0. 요청 시각은 이보다 2분 앞선다. |
| `planType` | 문자열 | `FULL_PLAN` 또는 `TRUCK_TARGETS` |
| `stations` | 배열 | 재고를 확보한 대여소. 빈 배열은 허용하며 기준판 매핑 단계에서 빈 결과와 미지원 정책 ID(`na-`와 해시 앞 32자)를 반환한다. |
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

**운영 기준**　Prediction은 `baseTime` 2분 전에 입력을 수집하고 추론을 요청한다. 재고·누적 실적은 관측 마감 이후의 거래를 포함하지 않는다. 현재 검증기는 `snapshotAt ≤ baseTime`을 검사하고 정확히 2분 차이를 강제하지 않는다. 대여소 시각에는 센터와 같은 10분 만료 검사가 없다. 오래된 재고 제외 기준은 Prediction과 맞춘다.

#### 2.3 센터 `centers[]`와 API-FOP-40 변환

| 계획 유형 | `operationsAvailable` | 센터에 넣을 키 |
|---|---|---|
| FULL_PLAN | false | `centerId`, `operationsAvailable`만 |
| FULL_PLAN | true | 위 두 키와 아래 현황 전체 |
| TRUCK_TARGETS | false | `centerId`, `operationsAvailable`, `currentPlan`만 |
| TRUCK_TARGETS | true | 두 공통 키, 현황 전체, `currentPlan` |

현황 미수신 시 제외할 키에 null이나 0을 넣으면 422다. 반대로 **확인된 차량 0대**는 true와 실제 수치를 보낸다. v1의 현황 유효 범위는 `baseTime − 10분 < snapshotAt ≤ baseTime`이다. 운영 규칙의 트럭 목표 계산에는 이 중 T−2분 관측 마감까지의 현황만 사용한다. 정확히 10분 전은 오래된 현황으로 본다. 센터의 `snapshotAt`에는 현황을 실제 조회한 시각을 기록한다.

| FieldOps 제공값 | AI 현황 필드 | 형식과 의미 |
|---|---|---|
| 현황 조회 시각 | `snapshotAt` | Prediction이 센터 현황을 조회한 시각. 마지막 편성 확정 시각과 구분한다. |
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

운영 서버는 과거 평균으로 만든 규칙 계획(`rule-` 뒤 32자리 소문자 16진수)에서만 정책을 갱신한다. 예측 전용·구버전 계획은 수요 예측을 유지하고 해당 센터의 정책은 보류한다. 전환 시 새 `FULL_PLAN`을 받고, Prediction은 발급된 ID와 재고 기준을 수정 없이 돌려준다. 아래 예시의 ID는 형식 설명용이다.

### 3. 응답 적용

운영 저장 한도는 `policyId`, `planId`, `forecastVersion`, `policyVersion` 각각 **40자 이하**다. 미지원 응답의 정책 번호도 포함한다. 재시도 시 같은 회차·입력·모델 판본의 ID를 유지하고 중간 갱신은 기존 계획 번호를 보존한다. 새 정책·계획 ID는 접두어 뒤에 해시 앞 32자를 붙인다. [운영 서버 검사](../../tests/test_inference_server.py)에서 두 응답 유형의 40·41자 경계를 검증한다. 한도를 넘는 기존 계획 ID는 자르지 않고 요청을 422로 거절한다.

v1 JSON 응답에서는 `forecastVersion`과 `policyVersion`의 원본이 40자 이하거나 `null`이면 해당 값을 그대로 반환한다. 40자를 초과하면 원본의 UTF-8 바이트를 SHA-256으로 해시하고, 소문자 16진수 앞 32자에 각각 `ml-`, `rl-`을 붙여 35자 공개 식별자로 반환한다. Python 응답 모델은 원본 판본을 보존한다.

| 경로 | 형식과 해석 |
|---|---|
| 최상위 `requestId`, `tenantId`, `policySeq`, `baseTime`, `planType` | 요청과 모두 일치해야 한다. |
| `policyId`, `policyUntil` | 정책 결과 ID, `baseTime + 10분` 만료 시각. ID를 UUID로 한정하지 않는다. |
| `forecastVersion`, `policyVersion` | 운영 서버가 사용하는 모델 C 판본과 마일리지·트럭 정책 조합의 승인 배포판(`release.version`)에 공개 식별자 규칙을 적용한다. 해당 결과를 제공한 지점이 전혀 없으면 각 필드는 `null`이다. |
| `stations[]` | 요청 지점마다 한 행. `stationId`, `centerId` 유지. 누락·중복·추가 불가 |
| `centers[]` | 결과가 있는 센터만 포함한다. 빈 배열 가능 |
| `stations[].predictionAvailable`, `rlAvailable` | 예측 제공, 마일리지·트럭 목표 동시 제공 여부. 각각 아래 객체가 null이 아닌지와 일치해야 한다. |
| `stations[].predictions` | null 또는 시간별 객체. 전체는 `"30"`, `"60"`, `"120"`, 갱신은 `"30"`, `"60"`만 |
| 각 시간의 `rental`, `return`, `inventory` | 누적 예상 대여·반납량과 예상 재고. 소수 허용. 누적량은 음수·감소 불가. 재고는 `normalInventory − rental + return`이며 음수 가능 |
| `stations[].mileage` | null 또는 `rentalMileageEnabled`, `rentalMileage`, `returnMileageEnabled`, `returnMileage`. 방향별 금액은 0~300 정수 P, 0이면 false, 양수면 true. 운영 선택지는 미지급 또는 한 방향 100·200P다. 거래당 합산 한도 300P는 Mileage가 적용한다. |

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

#### 서울·대전 FieldOps 긴급 수거 판정

운영 중인 대여소에서 유효한 재고 기준과 최신 정상 재고를 확인한 뒤 FieldOps가 판정한다. 예측 요청과 같은 필드명으로 표현하면 `normalInventory >= 4 * capacity`다. 거치율을 반올림하지 않는다. 실재고 또는 거치대 수가 미확인되거나 거치대 수가 0이면 판정을 보류한다.

| 실제 거치대 수 | 정상 재고 | 거치율 | 처리 |
|---:|---:|---:|---|
| 20 | 79 | 395% | 일반 수거 검토 |
| 20 | 80 | 400% | 긴급 수거 |
| 20 | 81 | 405% | 긴급 수거 |

Prediction은 관측한 재고와 실제 거치대 수를 그대로 보낸다. `capacity`를 4배로 바꾸거나 긴급 여부 필드를 추가하지 않는다. 예상 재고·권장 최댓값은 판정에 쓰지 않는다. `PICKUP`은 수거 방향을 나타내며 긴급 여부는 현장에서 다시 판단한다.

### 4. 연속 호출 예시

아래 예시는 같은 센터의 08:00 계획을 다음 회차에 재사용한다. `snapshotAt`은 실제 관측 시각이고 `baseTime`은 정책을 적용할 시각이다.

#### 07:58 전체 계획 요청 · 08:00 적용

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
      "snapshotAt": "2027-01-09T07:58:00+09:00",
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
      "snapshotAt": "2027-01-09T07:58:00+09:00",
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

#### 08:00 적용분 전체 계획 응답 · 200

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

#### 08:08 중간 갱신 요청 · 08:10 적용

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
      "snapshotAt": "2027-01-09T08:08:00+09:00",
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
      "snapshotAt": "2027-01-09T08:08:00+09:00",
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

#### 08:10 적용분 중간 갱신 응답 · 200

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

**부분 성공은 HTTP 200**으로 응답한다. 호출자는 성공한 대여소까지 다시 요청하지 않는다.

| 상황 | 해당 지점 | 나머지 지점 |
|---|---|---|
| 대여소 매핑 실패, 개별 피처 누락·변환 실패, 대전 학습 ID 충돌, 모델 C 출력 중 NaN·Inf | 두 지원 플래그 false, 예측·마일리지 null, 센터 결과에서 제외 | 유효한 관측과 예측으로 정상 처리 |
| 마일리지 점수 오류, 예산 미수신, 센터 현황·작업량 누락 등 | 가능한 예측과 유효한 전체 계획 기준을 유지하고 두 정책을 보류 | 공통 장애가 영향을 미치지 않는 범위에서 제공 |
| 재고 배열이 비어 있거나 전체 미운영 | 빈 결과 또는 각각 미지원, 결과 없는 판본은 null | 재시도하지 않음 |

비어 있지 않은 요청의 전체 매핑 실패, 필수 입력 공급 장애, 모델 C 출력 구조 오류 또는 모든 예측 행의 실패는 503이다. 요청 자체의 형식 오류·중복·센터 소속 충돌은 지점별로 건너뛰지 않는다. 미지원 지점은 0건, 0P, 트럭 미개입이나 기존 방문 취소로 해석하지 않는다.

| HTTP | 오류 코드 | 대표 조건 | 재시도 |
|---|---|---|---|
| 400 | `INVALID_JSON` | JSON 구문 오류, 읽을 수 없는 본문 | 없음 |
| 401 | `UNAUTHORIZED` | 서비스·지자체 자격 또는 AI 전용 토큰 검증 실패 | 없음 |
| 403 | `FORBIDDEN` | 인증된 지자체와 요청 경로 불일치 | 없음 |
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
4. 미리 도착한 결과는 `baseTime`에 저장·발행한다. 이때 저장이 조금 늦게 끝나도 적용 시작은 `baseTime`이다. 늦게 도착한 유효한 결과만 저장 시각부터 적용하며 `policyUntil`은 연장하지 않는다. 동일 지역·회차의 중복 저장과 발행을 막는다. 늦거나 무효인 응답으로 기존 작업을 지우지 않는다. 미수신 시 규칙 배차로 전환하는 세부 조건은 FieldOps와 합의한다.

### 6. 시험 자료 사용법

동봉한 `examples.json`에서 원하는 항목의 **request 값만** 본문에 넣는다. 운영 진입점에는 [인증 헤더](#내부-호출-인증)를 별도로 보낸다. response는 모의 응답 검증에 사용한다. 기본 서버가 이 값을 고정 반환하지 않는다. OpenAPI는 현행 서버에서 추출해 정상 요청·응답 예시를 추가했다. 필드 사이의 조건은 위 표와 함께 적용한다.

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

### 서울 학습과 운영 입력 대조

`[실험결과]` [마감 경계 회귀 검사](../../tests/test_split_api.py)에서 07:57:59와 07:58:00의 모의 대여를 차례로 발생시킨다. 08시 적용은 첫 건만, 08:10 적용은 두 건 모두를 최근 30분 실적으로 사용한다. 대여소 스냅샷은 마감 정각, 센터는 마감 직전 1마이크로초의 합성 입력이다. 과거 수신 시각을 추정하는 검사가 아니다.

서울 과거 평균 경로는 통합·분리 API에서 같은 기본 근무표를 조회한다. 분리 요청을 실제 형식으로 변환하고 E0-A 24열, T 57열(시각 오차 허용 1e-7), 유효 행·행동 제한, 고정 행동의 지급 제안과 배송 목표를 확인한다. 08:10 요청은 08시 응답의 계획 ID와 재고 범위를 재사용한다. 이 검사는 입력·처리 일치성 확인이며 배포 가중치 성능이나 실서버 통신 시험은 별도다.
