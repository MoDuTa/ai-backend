# 모두타 AI 추론 API 연동 명세서

[문서 목차](../README.md) · [근거 기록 규칙](../README.md#근거-기록-규칙)

**v2 분리형 연동 명세 · 2026-12-30 · 서울 따릉이 `001` / 대전 타슈 `002` · Prediction, Mileage, FieldOps, AI**

> **이번 변경의 핵심**
> Prediction은 같은 회차의 대여소 정보를 한 번 준비해 수요 예측·마일리지·트럭 API를 병렬 호출합니다. **세 요청 모두 예산 정보를 보내지 않습니다.** AI는 대여소별 포인트를 제안하고, Mileage가 시민 표시액과 최종 지급액을 결정합니다.

[백엔드 연동 이슈 #105](https://github.com/MoDuTa/backend/issues/105)와 후속 협의를 토대로 작성한 [분리 API 계약](openapi-split.json)입니다. 서버를 `--mode split`으로 실행하고 Prediction도 세 경로를 사용하도록 전환한 뒤에 적용합니다. 기본 v1과 통합 v2의 `/predict`를 사용하는 환경은 [실행 모드별 계약](api.md)을 확인하세요. JSON 예시는 대여소 한 곳으로 줄인 가상 사례입니다.

| 합의 상태 | 내용 |
|---|---|
| 양측이 확인한 방향 | 3개 API 병렬 호출, 예산 미전송, 내부 인증 헤더, API별 순번·저장·발행, 보류와 0 구분 |
| 백엔드 처리 방침 | 적용 2분 전 집계, 전 지점 보류 시 재시도 없이 실패 집계, 30분 연속 실패 시 경보 |
| 구현 항목 | 대여소 마감 정각 허용, 지점별 기준정보 오류 격리, 개별 모델 버전, 운영 지점만 전송, 계획 없는 센터 처리 |
| 합의 후 반영 | `truckPlan` 필드와 기준 단독 저장, 직전 묶음 10분 유예, 준비 상태·오류 응답 및 추가 사유 코드 |

[호출 구성](#1-호출-구성) · [공통 요청](#2-공통-요청) · [공통 응답](#3-공통-응답) · [수요 예측](#forecast) · [마일리지](#mileage) · [트럭](#truck) · [오류 처리](#7-오류와-재시도) · [시험 환경과 준비물](#시험-환경과-준비물)

## 1. 호출 구성

내부 주소는 `http://ai-inference.ai:8000`, 공통 경로는 `/api/v2/tenants/{tenantId}`입니다. 본문은 UTF-8 JSON입니다.

| POST 경로 | 호출 주기 | 공통 요청 외 추가 필드 | 대여소별 결과 |
|---|---|---|---|
| `/forecast` | 매 10분 | 없음 | `forecast` · 30·60·120분 누적 대여량·반납량과 예상 재고 |
| `/mileage` | 매 10분 | 없음 | `mileage` · 대여·반납 제안 포인트 |
| `/truck` | 매 10분에 한 번 | `planType`, `centers` | `truck` · 적정 재고 기준, 재배치 방향과 목표 |

- 각 API에 **해당 지자체에서 운영 중인 전체 대여소를 한 번에** 보냅니다. 다른 API의 응답을 기다리거나 그 값을 입력에 넣지 않습니다.
- 트럭은 짝수 정각에 `FULL_PLAN` 한 번으로 새 재고 기준과 첫 목표를 받습니다. 중간 회차에는 `TRUCK_TARGETS`만 호출합니다.
- Prediction은 API별로 응답을 검증·저장·발행합니다. 한 API가 실패하면 다른 API의 정상 결과는 예정대로 적용합니다.

### 준비 상태와 버전 고정

`GET /readyz/{tenantId}`에도 세 POST와 같은 `X-Internal-Service: prediction`, `X-Tenant-ID`, `X-Internal-Token`, `X-Request-ID`를 사용합니다. 본문은 없습니다. #119의 Bearer 인증을 내부 헤더 방식으로 변경했습니다.

| 상태 | HTTP | 응답 예시 |
|---|---|---|
| 준비 완료 | 200 | `{"ready":true,"missing":[],"bundleVersion":"bundle-001-01","truckPolicy":"T"}` |
| 일부 구성 미준비 | 503 | `{"ready":false,"missing":["forecast"],"bundleVersion":"bundle-001-01","truckPolicy":"RULE"}` |
| 묶음 자체를 읽을 수 없음 | 503 | `{"ready":false,"reason":"BUNDLE_UNAVAILABLE"}` |

`missing`의 후보는 `forecast`, `average`, `mileage`, `offer_network`, `calendar`입니다. T 대신 규칙으로 처리할 수 있으면 `truckPolicy=RULE`입니다. 일부 미준비 시에도 유효한 묶음 버전이 있으면 세 API의 성공 여부를 개별 판단합니다. 묶음 버전이 없으면 임의 버전을 만들지 않습니다.

최상위 `bundleVersion`은 호출에 사용한 묶음 버전입니다. 지점별 결과의 `policy`와 `version`은 실제 적용된 모델 또는 규칙과 그 개별 버전으로 구분합니다. 예측 모델과 전처리가 같다면 마일리지만 교체해도 예측 버전은 유지합니다. 규칙 대체 시에는 규칙 버전, 산출 보류 시에는 `policy=null`, `version=null`을 적용합니다. ID·버전 문자열은 저장 한도 40자에 맞춥니다.

Prediction은 호출마다 `bundleVersion`을 저장하고 대여소별로 `policy`, `version`, `reason`을 기록합니다. 같은 회차에서 API별 조회 시각 차이로 버전이 엇갈리지 않도록 세 요청에 사용할 묶음을 한 번만 선택합니다.

정상 교체 시 **지역별 직전 정상 묶음 한 개를 전환 시각부터 10분 미만까지** 추가로 허용하는 안을 적용합니다. 새 회차는 최신 묶음을 조회하고 이미 시작한 회차의 세 요청과 재시도는 같은 버전으로 고정합니다. 요청한 버전을 제공할 수 없거나 해당 회차에 쓸 수 없는 판본이면 `409 BUNDLE_MISMATCH`를 반환합니다. 장애로 철회한 판본은 유예 대상에서 제외합니다. 여러 Pod가 같은 전환 기준과 두 판본을 사용할 수 있는지 배포 시험에서 확인해야 합니다. 버전 충돌도 0P로 저장하지 않습니다.

## 2. 공통 요청

### 헤더

| 이름 | 값 |
|---|---|
| `Content-Type` | `application/json` |
| `X-Internal-Service` | `prediction` |
| `X-Tenant-ID` | 경로와 동일한 지자체 ID |
| `X-Internal-Token` | 호출 서비스·지자체별 AI 전용 토큰. 실제 값은 로그에 남기지 않습니다. |
| `X-Request-ID` | 요청 추적 ID. 본문 `requestId`와 같은 값을 권장하며 재시도 시 유지합니다. |

### 요청 본문

별도 표시가 없는 필드는 필수입니다. `null`을 허용하는 필드도 키를 포함합니다. 날짜와 시각은 한국 표준시 ISO 8601 문자열로 보냅니다.

| 필드 | 형식 | 설명 |
|---|---|---|
| `tenantId` | 문자열 | 서울 `001`, 대전 `002`. 경로·헤더·본문 모두 일치하며 선행 0을 보존합니다. |
| `requestId` | 문자열 | API별 논리 요청 ID. 같은 회차의 세 API에 서로 다른 ID를 부여합니다. |
| `policySeq` | 0 이상 정수 | 지자체·API별 증가 순번. 트럭의 `FULL_PLAN`과 `TRUCK_TARGETS`는 같은 순번을 이어서 사용합니다. 서로 다른 API는 같은 숫자를 사용할 수 있습니다. |
| `baseTime` | 시각 | 적용 시작 시각. 10분 경계이며 초는 00입니다. |
| `bundleVersion` | 문자열 | 해당 지자체의 배포 묶음 버전. 같은 회차와 재시도에서 유지합니다. |
| `stations` | 배열 | 대여소당 한 행. 중복 ID를 허용하지 않습니다. |

### stations[] 한 행

| 필드 | 형식 | 설명 |
|---|---|---|
| `stationId` | 문자열 | 백엔드 서비스 대여소 ID. 기준정보 CSV의 `stationNo`에 매핑합니다. 원천 고정 ID인 `sourceStationId`와 구분합니다. |
| `centerId` | 문자열 | 담당 센터 ID. 해당 지자체의 유효한 요청값이 CSV보다 우선합니다. |
| `operating` | boolean | 운영 여부 |
| `capacity` | 양의 정수 | 실제 거치대 수. 대전 시험·개발은 실측값이 없어 [합의한 모의 기준 10개](architecture.md#대전-독립형-배포-전-대조)를 사용합니다. 대여소별 변경 시 모델과 대조합니다. |
| `normalInventory` | 0 이상 정수 또는 null | 대여 가능한 정상 재고. 확인된 0대는 `0`, 미확인은 `null`입니다. 거치대보다 많아도 실제 수량을 보냅니다. |
| `snapshotAt` | 시각 | 재고의 기준 시각. 직전까지 집계한 경우 집계 종료 경계를 표시합니다. |
| `receivedAt` | 시각 | Prediction이 집계 결과를 수신한 시각. 대여소는 추적용으로 기록하며 신선도 판정에서 제외합니다. |
| `rentals`, `returns` | 각각 길이 3인 배열 | 직전 **[10분, 30분, 60분]** 누적 대여·반납 건수. 원소는 0 이상 정수 또는 `null`입니다. |

확인된 무거래는 0, 확인할 수 없는 구간은 해당 칸만 `null`로 보냅니다. 예를 들어 `[2, null, 10]`은 30분 값만 미확인입니다. 관측된 누적 건수는 긴 구간일수록 같거나 커야 합니다. 좌표, 날씨, 달력, 이웃 관계와 과거 통계는 AI 측에서 준비합니다.

### 지점 범위와 소속 판정

운영 중인 지점만 전송할 수 있습니다. 운영 중이나 재고를 모르는 지점은 포함하고 `normalInventory=null`로 보냅니다. 제외된 지점의 기존 정책은 만료 후 연장하지 않습니다. 센터 작업 목록과 계획에도 같은 소속 기준을 적용합니다.

같은 지자체에 속한 유효한 센터라면 요청의 `centerId`를 우선합니다. 담당 센터 변경 시 이전 센터의 계획을 승계하지 않고 `FULL_PLAN`으로 재생성합니다. 기준정보에 없거나 거치대 수가 다른 대여소는 요청의 ID를 그대로 돌려주고 해당 지점만 보류합니다. 타 지자체 접근, 중복 ID, 형식 오류는 요청 단위로 거절합니다.

### 관측 마감과 적용 시각

`cutoff = baseTime − 2분`으로 정합니다. 08:30 회차에서는 08:27:30경에 센터 운행 현황을 조회하고 08:28:05경 세 API를 호출합니다. 호출 가능 시각은 `cutoff ≤ 호출 시각 < baseTime + 10분`입니다.

| 자료 | 유효 조건 | 08:30 회차의 예 |
|---|---|---|
| 대여소 재고 | `cutoff − 10분 < snapshotAt ≤ cutoff` | 08:28 직전 상태는 `snapshotAt=08:28:00` 허용. 집계 결과 수신이 08:28 이후여도 허용 |
| 최근 대여·반납 | 마감 전 발생하고 입력을 고정하기까지 수신한 사건만 사용 | [08:18, 08:28), [07:58, 08:28), [07:28, 08:28) |
| 센터 현황 | `cutoff − 10분 < snapshotAt ≤ receivedAt < cutoff` | 08:27:30 관측·08:27:45 수신은 유효. 08:28 정각 수신은 무효 |

Prediction은 08:28 직전까지 발생한 사건 중 입력 고정 시점(08:28:05 기준)까지 도착한 건만 집계합니다. 08:28 정각 이후 발생분과 입력 고정 뒤 도착분은 제외합니다. AI는 합산 건수를 받으므로 개별 사건의 도착 시각은 Prediction에서 검증합니다. 재시도와 세 호출에 같은 관측을 사용합니다. 집계 결과의 전송 지연과 원천 사건의 지연 수신을 구분합니다. 실제 관측 시각을 임의로 앞당기지 않습니다. 학습과 운영의 원천 사건 범위가 같은지 동일 회차로 검증합니다.

조기 응답은 08:30부터 적용하고, 08:32에 도착한 응답은 유효한 최신 순번만 저장 시점부터 적용합니다. 08:40에는 해당 회차의 목표가 만료됩니다.

## 3. 공통 응답

최상위에는 요청의 `tenantId`, `requestId`, `policySeq`, `baseTime`, `bundleVersion`과 관측 마감 `cutoff`, 결과 배열 `stations`가 있습니다. 트럭 응답은 `planType`도 반환합니다.

각 행에는 `stationId`, `centerId`와 호출한 API의 결과 객체 하나가 들어갑니다. 트럭 `FULL_PLAN`에만 `truckPlan`을 추가합니다. **배열 위치 대신 `tenantId`와 `stationId`로 결합**합니다.

| 결과 객체 필드 | 형식 | 적용 기준 |
|---|---|---|
| `available` | boolean | 이 대여소에 적용 가능한 결과인지 판단합니다. |
| `reason` | 문자열 또는 null | 정상일 때 `null`, 보류·대체·근무 외 처리 시 사유 코드 |
| `policy` | 문자열 또는 null | 실제 사용한 모델·규칙. 결과를 산출하지 못하면 `null` |
| `version` | 문자열 또는 null | 실제 사용한 모델 또는 규칙의 개별 판본. 산출 보류 시 `null` |
| `validFrom`, `validUntil` | 시각 | 회차 결과의 적용 구간. 시작 포함, 종료 제외. 기본 10분입니다. |
| `value` | 객체 또는 null | 아래 API별 값. 보류 시 `null`입니다. |

HTTP 200이어도 지점별 `available`을 확인합니다. `false`이면 해당 결과를 보류합니다. 예측 0건, 미지급 0P, 트럭 작업 없음과 구분합니다.

<a id="forecast"></a>

## 4. 수요 예측 · POST /forecast

공통 요청만 사용합니다. 지도학습 모델 C는 매 회차 `forecast.value`에 `"30"`, `"60"`, `"120"`을 모두 반환합니다. 각 값은 **기준 시각부터 해당 시각까지의 누계**입니다.

| 필드 | 의미 |
|---|---|
| `rental` | 누적 예상 대여량. 0 이상, 소수 허용 |
| `return` | 누적 예상 반납량. 0 이상, 소수 허용 |
| `inventory` | `normalInventory − rental + return`. 트럭 예정량은 포함하지 않습니다. |

예를 들어 30분 누적 대여 5건, 60분 누적 대여 7건이면 30~60분 구간은 2건입니다. 두 누계를 더하지 않습니다. 예상 재고 −1은 한 대가 부족할 수 있다는 전망이므로 저장할 때 0으로 자르지 않습니다.

### 서울 · 08:10 수요 예측

`POST /api/v2/tenants/001/forecast`

**요청 본문**

```json
{
  "tenantId": "001",
  "requestId": "001-forecast-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "operating": true,
      "snapshotAt": "2027-01-09T08:08:00+09:00",
      "receivedAt": "2027-01-09T08:08:01+09:00",
      "capacity": 20,
      "normalInventory": 2,
      "rentals": [2, 6, 10],
      "returns": [1, 3, 7]
    }
  ]
}
```

**응답 본문 · HTTP 200**

```json
{
  "tenantId": "001",
  "requestId": "001-forecast-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "cutoff": "2027-01-09T08:08:00+09:00",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "forecast": {
        "available": true,
        "reason": null,
        "policy": "MODEL_C",
        "version": "model-c-001-v3",
        "validFrom": "2027-01-09T08:10:00+09:00",
        "validUntil": "2027-01-09T08:20:00+09:00",
        "value": {
          "30": {
            "rental": 5,
            "return": 2,
            "inventory": -1
          },
          "60": {
            "rental": 7,
            "return": 5,
            "inventory": 0
          },
          "120": {
            "rental": 12,
            "return": 11,
            "inventory": 1
          }
        }
      }
    }
  ]
}
```

<a id="mileage"></a>

## 5. 마일리지 · POST /mileage

공통 요청만 사용합니다. **지자체 일·월 예산, 잔액, 개인 한도, 예산 원장 판본은 필드 자체를 생략**합니다. 기본 24열과 [서울 선택 실험 28열](../models/reinforcement.md#서울-과거-평균-28열) 모두 AI 서버에서 입력을 만듭니다. Prediction의 요청 형식은 같습니다. 서울 28열은 월별 과거 평균표에서 60분을 읽습니다. 자료가 불완전한 지점은 4열에 −1을 사용하며 수요 예측 API 응답이나 트럭 현황을 가져오지 않습니다. 기동 검산은 평균이 없는 단일 지점으로 확인합니다.

서울 T는 학습 배차 조건을 복원합니다. 정기 회차 사이에는 개입률을 생략하고 규칙으로 위임합니다. 이때 규칙에 따른 목표 재고는 반환될 수 있습니다. 명시적 0% 결정과 구분하고 긴급 작업은 FieldOps 규칙에서 처리합니다.

| `mileage.value` 필드 | 형식 | 의미 |
|---|---|---|
| `rentalMileage` | 정수 P | 해당 대여소에서 대여할 때 제안하는 금액 |
| `returnMileage` | 정수 P | 해당 대여소에 반납할 때 제안하는 금액 |

E0-A의 (대여, 반납) 조합은 **(0, 0), (100, 0), (200, 0), (0, 100), (0, 200)** 중 하나입니다. 두 필드는 0이어도 생략하지 않습니다. E0-A를 적용할 수 없고 대체 규칙이 유효하면 `policy="C"`와 대체 사유를 반환합니다.

| 상황 | 백엔드 처리 |
|---|---|
| `available=true`, 양방향 0P | 이 회차의 정상 미지급 결정으로 저장 |
| `available=false`, `value=null` | AI 판단 보류로 기록. 임의의 0P 정책을 생성하지 않음 |
| 반납 100P 제안, 잔액 부족 | Prediction은 100P 제안을 보존하고 Mileage가 시민 표시액과 지급 여부를 결정 |

Mileage는 실제 대여·반납 시점에 적용된 각 대여소의 제안액을 확인합니다. 회당 합산 300P 상한, 개인 한도, 잔액과 중복 여부를 심사해 반납 후 승인·차감합니다. AI 응답에는 시민 표시액이나 지급 확정액이 없습니다.

트럭 현황 미수신이나 수요 예측 API 장애만으로 지급 제안을 보류하지 않습니다. E0-A와 규칙 C 모두 사용할 수 없는 지점만 보류합니다. 여기서 `MILEAGE_FALLBACK`은 장애 시 대체를 뜻합니다. `policy=E0-A`가 명시한 0P는 정상 결정입니다. 두 경로 모두 산출할 수 없을 때는 `NO_MILEAGE_POLICY`로 보류합니다. 모의 비교에서 C 또는 T의 상대 정책으로 고정한 규칙 지급은 재생의 `rule` 근거로 확인합니다. 장애 대체로 E0-A 적용률을 올리지 않습니다. [대전 단독 T의 운영 조건](architecture.md#대전-독립형-배포-전-대조)인 정상 지급 정책 C의 선택 기능과 구별합니다.

### 대전 · 08:10 반납 100P 제안

`POST /api/v2/tenants/002/mileage`

**요청 본문**

```json
{
  "tenantId": "002",
  "requestId": "002-mileage-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-002-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "stations": [
    {
      "stationId": "svc-002",
      "centerId": "center-002",
      "operating": true,
      "snapshotAt": "2027-01-09T08:08:00+09:00",
      "receivedAt": "2027-01-09T08:08:01+09:00",
      "capacity": 20,
      "normalInventory": 2,
      "rentals": [2, 6, 10],
      "returns": [1, 3, 7]
    }
  ]
}
```

**응답 본문 · HTTP 200**

```json
{
  "tenantId": "002",
  "requestId": "002-mileage-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-002-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "cutoff": "2027-01-09T08:08:00+09:00",
  "stations": [
    {
      "stationId": "svc-002",
      "centerId": "center-002",
      "mileage": {
        "available": true,
        "reason": null,
        "policy": "E0-A",
        "version": "e0a-002-v2",
        "validFrom": "2027-01-09T08:10:00+09:00",
        "validUntil": "2027-01-09T08:20:00+09:00",
        "value": {
          "rentalMileage": 0,
          "returnMileage": 100
        }
      }
    }
  ]
}
```


<a id="truck"></a>

## 6. 트럭 재배치 · POST /truck

공통 요청에 `planType`과 `centers[]`를 추가합니다. AI는 배차용 과거 평균으로 적정 재고를 계산하고, 트럭 정책 T로 개입률을 정합니다. 수요 예측 모델 C와 마일리지 E0-A의 응답은 필요하지 않습니다. FieldOps는 차량과 경로를 정하고 작업을 실행합니다.

| 구분 | `FULL_PLAN` | `TRUCK_TARGETS` |
|---|---|---|
| 호출 시점 | 00·02·04시 등 짝수 정각 또는 계획 복구 | 그 사이의 10분 회차 |
| `centers[].currentPlan` | 생략 | 유효한 계획이 있는 센터만 전달. 없는 센터는 키 생략 |
| 재고 기준 | 새 계획 ID와 최소·목표·최대 재고 산출 | 계획 ID·기준·만료 시각 유지 |
| 작업 목표 | 첫 회차의 방향과 목표 산출 | 최신 재고·작업 현황으로 방향과 목표 갱신 |

기존 계획이 유실·만료됐거나 담당 센터가 변경된 회차에는 해당 지자체에서 `FULL_PLAN`을 호출합니다. 이전 센터의 계획에 해당 지점을 남기지 않습니다. 08:30에 복구한 계획도 다음 짝수 정각인 10:00에 만료됩니다.

### 센터와 미완료 작업

**편성 차량 수는 AI 서버에서 산출합니다.** Prediction은 기존 `activeTruckCount`만 전송합니다. T의 57번째 입력은 회차 적용 시각의 센터별 근무표에서 계산하며, 재고·운행 현황은 관측 마감 시각을 따릅니다. 서비스 센터 번호와 학습 번호가 다르면 배포 묶음의 `centerMap`을 사용합니다. 대응하는 근무표가 없는 신규 센터에는 적용 가능한 규칙을 사용합니다. [근무표·판본 기준](architecture.md#분리-api-전환-작업)을 참고하세요. 신규 대전 모델은 [배포 전 동등성 검사](architecture.md#신규-대전-학습과-추론의-동등성-검사)에서 업무 중 차량 집계 범위와 근무 시작 시각의 규칙 위임, 저장된 배차 주기를 확인한 뒤 전환합니다.

| `centers[]` 필드 | 형식 | 의미 |
|---|---|---|
| `centerId` | 문자열 | 같은 지자체 내 센터 식별자 |
| `operationsAvailable` | boolean | 최신 운행 현황을 확인할 수 있는지 표시 |
| `snapshotAt`, `receivedAt` | 시각 | 센터 현황 관측·수신 시각. 둘 다 관측 마감보다 앞서야 합니다. |
| `planVersion` | 0 이상 정수 | 백엔드의 작업 편성 버전. AI 재고 계획의 `planId`와 별도로 관리 |
| `activeTruckCount` | 0 이상 정수 | 현재 운행 중인 차량 수 |
| `normalLoad`, `damagedLoad`, `freeCapacity` | 각각 0 이상 정수 | 센터 차량의 정상 자전거 적재량, 고장 자전거 적재량, 남은 적재 공간 합계. 단위는 대 |
| `stations` | 배열 | 센터 관할 대여소별 작업 현황 |
| `currentPlan` | 객체 | 목표 갱신 시 전달할 기존 재고 기준 |

- **운행 차량이 0대임을 확인**했다면 `operationsAvailable=true`, `activeTruckCount=0`으로 보내고 다른 현황 필드도 채웁니다.
- **미수신·마감 초과**라면 `operationsAvailable=false`로 보내고 현황 필드를 생략합니다. 센터 ID와 갱신 시 유효한 `currentPlan`은 유지합니다. 유효한 계획이 없는 센터는 `currentPlan`을 생략합니다. 갱신 요청에서는 해당 센터의 목표만 보류합니다. 시각을 보정하거나 차량 수를 0으로 채우지 않습니다.

| `centers[].stations[]` 필드 | 형식 | 의미 |
|---|---|---|
| `stationId` | 문자열 | 공통 대여소 목록의 해당 센터 소속 ID |
| `pendingDeliveryQty`, `pendingPickupQty` | 각각 0 이상 정수 | 이미 배정됐으나 아직 완료되지 않은 배치·수거 수량 |
| `inProgress`, `arrivalProtected` | 각각 boolean | 작업 진행 중 여부, 도착 임박으로 인한 변경 제한 여부 |
| `nextEta` | 시각 또는 null | 다음 도착 예정 시각. 예정이 없으면 `null` |

작업이 없다고 확인된 지점도 수량 0, 상태 `false`, ETA `null`로 포함합니다. 행이 누락된 경우에는 작업 유무를 확인할 수 없습니다.

### 운행 현황이 없어도 전체 계획의 재고 기준을 저장하는 방법

재고·거치대 수와 배차용 수요 자료로 기준을 계산할 수 있다면 운행 현황이 없어도 최소·목표·최대 재고를 제공합니다. **기준과 작업 목표를 독립적으로 저장할 수 있도록** `FULL_PLAN`의 대여소 행에 `truckPlan`을 `truck`과 같은 단계에 추가하는 방식을 제안드립니다.

```json
{
  "stationId": "svc-001",
  "centerId": "center-001",
  "truckPlan": {
    "planId": "plan-00000000000000000000000000000001",
    "planFrom": "2027-01-06T08:00:00+09:00",
    "planUntil": "2027-01-06T10:00:00+09:00",
    "minInventory": 5,
    "targetInventory": 10,
    "maxInventory": 15
  },
  "truck": {
    "available": false,
    "reason": "OPERATIONS_UNAVAILABLE",
    "policy": null,
    "version": null,
    "validFrom": "2027-01-06T08:00:00+09:00",
    "validUntil": "2027-01-06T08:10:00+09:00",
    "value": null
  }
}
```

전체 계획에서 기준을 계산할 수 없으면 `truckPlan=null`입니다. 목표까지 성공한 경우 기존 `truck.value`의 계획 필드도 같은 값을 유지합니다. 갱신 회차에는 기존 `currentPlan`을 사용합니다. 모든 목표가 보류돼도 유효한 기준은 저장해 시민 지도와 다음 회차에 사용합니다. 목표 보류는 신규 배차 승인으로 해석하지 않습니다.

### 응답값과 다음 요청 구성

| `truck.value` 필드 | 형식과 의미 |
|---|---|
| `planId`, `planFrom`, `planUntil` | 센터별 재고 계획 ID와 기준 시작·종료 시각 |
| `minInventory`, `targetInventory`, `maxInventory` | 대여소별 최소·목표·최대 권장 재고. 0 이상 정수이며 최소 ≤ 목표 ≤ 최대 |
| `interventionPercent` | T가 정한 개입률 0·50·100 중 하나. 규칙 적용 시 `null` |
| `truckAction` | `DELIVERY` 배치, `PICKUP` 수거, `NONE` 작업 없음 |
| `truckTargetInventory` | 이번 회차의 작업 후 목표 재고. 0 이상 정수이며 `NONE`이면 `null` |

Prediction은 `FULL_PLAN`의 `truckPlan`을 기준으로, 목표 보류 여부와 무관하게 유효한 결과를 `tenantId`, `centerId`, `planId`로 묶어 저장합니다. 목표 갱신 요청에는 다음 매핑을 적용합니다.

| 전체 계획 응답 | 다음 요청의 `centers[].currentPlan` |
|---|---|
| `truckPlan.planId` | `planId` 그대로 전달 |
| `truckPlan.planFrom`, `truckPlan.planUntil` | `validFrom`, `validUntil` |
| 각 `stationId`와 `truckPlan`의 권장 재고 3개 | `stations[]`에 `stationId`, `minInventory`, `targetInventory`, `maxInventory`만 전달 |

**08:00 전체 계획은 10:00까지 유효하지만 첫 작업 목표는 08:10에 만료됩니다.** `truck.validUntil`을 `currentPlan.validUntil`로 복사하면 첫 갱신부터 계획이 만료됩니다.

### FieldOps 적용 기준

T의 일반 목표는 배치 시 최소부터 목표까지, 수거 시 목표부터 최대까지의 범위에 들어갑니다. 다만 규칙에서 기존 잔량만 유지할 때는 예외가 있습니다. 예를 들어 최소 5대, 현재 3대, 기존 배치 예정 1대라면 추가 배정 없이 목표 4대를 유지할 수 있습니다. **모든 응답에 권장 범위를 강제해 전체를 거절하지 않습니다.** `NONE`은 목표가 `null`이며, 배치·수거는 관측 재고를 기준으로 각각 증가·감소 방향의 0 이상 정수입니다. 기배정량은 FieldOps가 한 번만 차감합니다.

AI가 주는 목표는 기배정 수량을 차감하기 전의 **작업 후 총재고**입니다. 현재 2대, 목표 10대, 이미 배치 예정인 자전거가 3대라면 추가 배치 후보는 `10 − 2 − 3 = 5대`입니다. FieldOps가 같은 방향의 미완료분을 한 번만 차감하고, 진행 중·도착 임박 작업을 보호합니다. 실제 처리한 수량만 재고에 반영합니다.

| 결과 또는 상황 | 처리 |
|---|---|
| `policy=T`, 개입률 0% | T가 선택한 유효한 0%로 기록 |
| `policy=RULE`, 개입률 `null` | T 미연결·장애 시 적용 가능한 규칙으로 계산한 목표 사용 |
| 유효한 `NONE` | 해당 회차의 명시적 작업 없음으로 처리. 보호 작업은 유지 |
| `OPERATIONS_UNAVAILABLE` 또는 목표 누락·만료 | 유효한 재고 기준과 최신 현장 정보가 있으면 FieldOps 규칙으로 복귀. 일반 신규 작업은 권장 범위에서 3대 이상 벗어난 지점부터 검토 |
| `PLAN_UNAVAILABLE` 또는 재고 기준 만료 | 신규 일반 작업을 보류하고 Prediction이 전체 계획 복구 요청 |
| FieldOps에서도 현장 상태 미확인 | 신규 작업 배정을 보류하고 기존 보호 작업 유지 |
| 배차 마감 이후 목표 도착 | 마감된 회차를 다시 배차하지 않고, 유효기간이 남아 있을 때만 다음 계산에 사용 |

서울·대전 모두 운영 중인 대여소에서 최신 정상 재고, 유효한 기준과 양수 거치대 수를 확인한 뒤 **거치율 400% 이상**이면 긴급 수거를 우선합니다. 거치대 20개라면 79대는 일반 판단, 80대부터 긴급 수거 대상입니다. 시민 반납 허용 상한은 별도 기준을 따릅니다.

### 서울 · 08:00 전체 계획

`POST /api/v2/tenants/001/truck`

**요청 본문**

```json
{
  "tenantId": "001",
  "requestId": "001-truck-20270109-0800",
  "policySeq": 48,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:00:00+09:00",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "operating": true,
      "snapshotAt": "2027-01-09T07:58:00+09:00",
      "receivedAt": "2027-01-09T07:58:01+09:00",
      "capacity": 20,
      "normalInventory": 2,
      "rentals": [2, 6, 10],
      "returns": [1, 3, 7]
    }
  ],
  "planType": "FULL_PLAN",
  "centers": [
    {
      "centerId": "center-001",
      "operationsAvailable": true,
      "snapshotAt": "2027-01-09T07:56:00+09:00",
      "receivedAt": "2027-01-09T07:57:00+09:00",
      "planVersion": 3,
      "activeTruckCount": 2,
      "normalLoad": 12,
      "damagedLoad": 1,
      "freeCapacity": 17,
      "stations": [
        {
          "stationId": "svc-001",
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

**응답 본문 · HTTP 200**

```json
{
  "tenantId": "001",
  "requestId": "001-truck-20270109-0800",
  "policySeq": 48,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:00:00+09:00",
  "cutoff": "2027-01-09T07:58:00+09:00",
  "planType": "FULL_PLAN",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "truck": {
        "available": true,
        "reason": null,
        "policy": "T",
        "version": "t-001-v1",
        "validFrom": "2027-01-09T08:00:00+09:00",
        "validUntil": "2027-01-09T08:10:00+09:00",
        "value": {
          "planId": "rule-00000000000000000000000000000001",
          "planFrom": "2027-01-09T08:00:00+09:00",
          "planUntil": "2027-01-09T10:00:00+09:00",
          "minInventory": 5,
          "targetInventory": 10,
          "maxInventory": 15,
          "interventionPercent": 100,
          "truckAction": "DELIVERY",
          "truckTargetInventory": 10
        }
      },
      "truckPlan": {
        "planId": "rule-00000000000000000000000000000001",
        "planFrom": "2027-01-09T08:00:00+09:00",
        "planUntil": "2027-01-09T10:00:00+09:00",
        "minInventory": 5,
        "targetInventory": 10,
        "maxInventory": 15
      }
    }
  ]
}
```

### 서울 · 08:10 목표 갱신

`POST /api/v2/tenants/001/truck`

**요청 본문**

```json
{
  "tenantId": "001",
  "requestId": "001-truck-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "operating": true,
      "snapshotAt": "2027-01-09T08:08:00+09:00",
      "receivedAt": "2027-01-09T08:08:01+09:00",
      "capacity": 20,
      "normalInventory": 2,
      "rentals": [2, 6, 10],
      "returns": [1, 3, 7]
    }
  ],
  "planType": "TRUCK_TARGETS",
  "centers": [
    {
      "centerId": "center-001",
      "operationsAvailable": true,
      "snapshotAt": "2027-01-09T08:06:00+09:00",
      "receivedAt": "2027-01-09T08:07:00+09:00",
      "planVersion": 4,
      "activeTruckCount": 2,
      "normalLoad": 12,
      "damagedLoad": 1,
      "freeCapacity": 17,
      "stations": [
        {
          "stationId": "svc-001",
          "pendingDeliveryQty": 3,
          "pendingPickupQty": 0,
          "inProgress": false,
          "arrivalProtected": false,
          "nextEta": "2027-01-09T08:25:00+09:00"
        }
      ],
      "currentPlan": {
        "planId": "rule-00000000000000000000000000000001",
        "validFrom": "2027-01-09T08:00:00+09:00",
        "validUntil": "2027-01-09T10:00:00+09:00",
        "stations": [
          {
            "stationId": "svc-001",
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

**응답 본문 · HTTP 200**

이미 3대가 배치 예정이므로 T는 이 지점의 결정을 규칙에 위임합니다. 개입률은 `null`입니다. 현재 재고 2대에서 목표 재고 10대까지 필요한 8대 중 기배정 3대를 FieldOps가 한 번 차감하면 추가 배치량은 5대입니다.

```json
{
  "tenantId": "001",
  "requestId": "001-truck-20270109-0810",
  "policySeq": 49,
  "bundleVersion": "bundle-001-01",
  "baseTime": "2027-01-09T08:10:00+09:00",
  "cutoff": "2027-01-09T08:08:00+09:00",
  "planType": "TRUCK_TARGETS",
  "stations": [
    {
      "stationId": "svc-001",
      "centerId": "center-001",
      "truck": {
        "available": true,
        "reason": "TRUCK_FALLBACK",
        "policy": "RULE",
        "version": "fieldops-v1",
        "validFrom": "2027-01-09T08:10:00+09:00",
        "validUntil": "2027-01-09T08:20:00+09:00",
        "value": {
          "planId": "rule-00000000000000000000000000000001",
          "planFrom": "2027-01-09T08:00:00+09:00",
          "planUntil": "2027-01-09T10:00:00+09:00",
          "minInventory": 5,
          "targetInventory": 10,
          "maxInventory": 15,
          "interventionPercent": null,
          "truckAction": "DELIVERY",
          "truckTargetInventory": 10
        }
      }
    }
  ]
}
```

## 7. 오류와 재시도

**HTTP 200**에서 유효한 지점은 적용하고 나머지는 보류 사유를 기록합니다. 모든 지점이 보류라면 해당 지자체·API 실패로 집계하고 30분 연속 발생 시 운영 경보를 발송합니다. 트럭 목표가 모두 보류여도 유효한 재고 기준은 저장합니다. 형식 오류 또는 요청과 다른 회차·버전의 200 응답은 발행하지 않습니다.

### 지점별 사유 코드

아래는 분리 API에 제안하는 전체 지점별 코드입니다. `STATION_NOT_FOUND`와 `CAPACITY_MISMATCH`는 지점별 보류 전환에 따라 추가합니다. 예산 관련 코드는 제외합니다.

| 구분 | reason |
|---|---|
| 정상 | `null` |
| 공통 보류 | `CLOSED` 운영 중지, `INVENTORY_UNAVAILABLE` 재고 미확인·시각 만료, `STATION_NOT_FOUND` 기준정보 미등록, `CAPACITY_MISMATCH` 거치대 수 불일치 |
| 예측 보류 | `MODEL_UNAVAILABLE` 모델 미준비, `MODEL_ERROR` 모델 실행 오류, `FORECAST_UNAVAILABLE` 지점 예측 누락, `INVALID_FORECAST` 결과값 오류 |
| 마일리지 보류 | `NO_MILEAGE_POLICY` 모델과 대체 규칙 모두 산출 불가 |
| 트럭 목표 보류 | `OPERATIONS_UNAVAILABLE` 운행·작업 현황 미확인, `PLAN_UNAVAILABLE` 유효 계획 없음, `RANGE_UNAVAILABLE` 적정 범위 산출 불가 |
| 적용 가능 | `MILEAGE_FALLBACK` 규칙 C 대체, `TRUCK_FALLBACK` 트럭 규칙 대체, `OFF_SHIFT` 근무 외 작업 없음 |

적용 여부는 `available`로 판단합니다. 대체 규칙이나 근무 외에는 사유가 있어도 적용 가능한 결과입니다.

### 요청 단위 오류

POST 요청 오류는 `{"detail":"BUNDLE_MISMATCH"}` 형식으로 통일합니다. **409 세 코드는 #119와 동일하고, 호출 시각이 허용 범위 밖인 경우에는 별도 코드가 있습니다.**

| HTTP | detail |
|---|---|
| 400 | `INVALID_REQUEST` JSON 구문 오류 |
| 401 / 403 | `UNAUTHORIZED` 인증 실패 / `FORBIDDEN` 지자체 권한 불일치 |
| 404 | `UNKNOWN_TENANT` 미지원 지자체 |
| 409 | `REQUEST_CONFLICT` 동일 ID 또는 순번에 다른 본문, `OUT_OF_ORDER` 순번·회차 역전, `BUNDLE_MISMATCH` 판본 불일치, `INVALID_SLOT` 호출 가능 시간 밖 |
| 422 | `INVALID_REQUEST` 스키마·중복 ID 오류, `WRONG_TENANT` 경로와 본문 불일치, `INVALID_STATION_OR_PLAN` 요청 전체의 소속·계획 구조 오류 |
| 500 / 503 | `INFERENCE_ERROR` 추론 오류 / `BUNDLE_UNAVAILABLE` 묶음 미준비, `TIMEOUT` 처리 시간 초과 |

네트워크 오류·시간 초과·500·503만 시도당 30초, 같은 요청으로 1회 재시도합니다. 409, 잘못된 200, 전체 지점 보류는 자동 재시도하지 않습니다.

Prediction은 응답의 지자체·요청 ID·순번·적용 시각·버전과 지점 ID를 대조하고, 트럭은 계획 유형도 확인합니다. 지자체·API별로 같은 요청은 한 번만 저장·발행합니다. 이미 적용한 순번보다 오래되거나 만료된 결과는 폐기하고 소급하지 않습니다. 한 API의 재시도나 실패로 다른 API의 정상 결과를 취소하지 않습니다.

## 8. 전환 작업과 연동 점검

### 시험 환경과 준비물

**백엔드 PC에서 모델을 직접 실행하려면 컨테이너가 모델 파일과 기준 데이터에 접근할 수 있어야 합니다.** AI팀이 공용 서버를 운영하면 백엔드는 호출 주소와 시험용 인증 정보만 받아 연동할 수 있습니다. 아래 일정은 2027년 1월 시험 목표이며, 이미지 발행과 공용 환경 가용 여부는 시험 전에 확인합니다.

| 목표일 | 시험 환경 | 확인할 내용 |
|---|---|---|
| 1월 4일까지 | 기준정보 사전 대조 | 백엔드가 서울·대전 CSV를 제공하고 AI팀이 지역별 매핑 성공률과 누락·중복 목록을 회신 |
| 1월 6일 | 시험용 모델을 포함한 로컬 Docker 이미지 | 서버 기동, 지역별 인증과 준비 상태, 세 API 병렬 호출, 응답 형식과 보류 처리 |
| 1월 7~8일 | AWS 공용 환경이 준비되면 EKS와 S3로 통합 검증 | Prediction의 결과 저장·발행, 재시도, 모델 교체·복구, Mileage·FieldOps 연동 |

1월 6일부터 공용 환경을 사용할 수 있으면 AI팀이 서버를 실행하고 백엔드가 직접 호출하는 방식을 우선합니다. 공용 환경 준비가 늦어지면 로컬에서 검증을 계속하고 S3 로딩과 EKS 내부 통신은 별도 시험으로 남깁니다.

#### 대여소 기준정보 전달

- **백엔드**는 시험 DB와 같은 서비스 ID를 사용하는 지역별 전체 CSV를 준비합니다. 필수 열은 `stationId,stationNo,centerId,changedAt,latitude,longitude,capacity` 7개입니다. `operating`은 실모델 입력 대조용 선택 열입니다.
- **AI팀**은 서울 `101`, 대전 `ST0003` 같은 `stationNo`를 문자열로 보존하고 지역별 학습 자료와 대조합니다. 매핑이 확인된 기준판을 시험용 모델과 함께 준비합니다. 기준판 변경 시 양 팀이 동일한 판본을 사용하는지 확인합니다.

분리 API는 서울 번호의 앞자리 0을 제거하고 대전의 `ST`와 숫자는 그대로 유지합니다. 공개 번호가 비었거나 형식이 잘못된 행, 정규화 후 같은 공개 번호를 공유하는 모든 행, 센터가 빈 행, 승인 모델에 없는 번호는 매핑에서 제외합니다. 세 API 모두 해당 지점만 `available=false`, `STATION_NOT_FOUND`로 보류합니다. 매핑된 지점은 요청의 센터를 우선합니다. 준비 상태는 현재 매핑이 있는 지점의 자료로 판정합니다.

같은 서비스 ID의 중복, 다른 지자체 자료 혼입, 유효 지점이 하나도 없는 파일은 거절합니다. 새 모델을 올릴 때는 승인 기준판의 검산 지점이 유효하고 E0-A 기준 응답이 일치해야 합니다.

#### 로컬 Docker 실행

운영 이미지와 합성 시험용 이미지를 분리합니다. `demo`는 기동할 때 두 지역의 CSV·정적 피처·합성 LightGBM 6개·24열 E0-A·규칙 배차 자료를 메모리에 만듭니다. 실모델이나 AWS 자격 증명은 필요 없습니다. 예측용 입력은 기동 회차부터 약 48시간분이며 월이 바뀌면 재기동합니다. 첫날 00시에는 전월 평균 경계로 일부 기능이 미준비일 수 있습니다.

```powershell
docker build -f Dockerfile.split --target demo -t moduta-ai:demo .
docker run --rm --name moduta-ai-demo -p 127.0.0.1:8000:8000 -e MODUTA_AI_TOKEN_SHA256_001 -e MODUTA_AI_TOKEN_SHA256_002 moduta-ai:demo
```

두 환경변수에는 각 지역의 서로 다른 시험 토큰을 SHA-256으로 해시한 소문자 64자리 값을 미리 설정합니다. 요청에는 해당 원문 토큰을 사용합니다. 실제 토큰이나 해시를 저장소에 올리지 않습니다. 종료는 별도 터미널에서 `docker stop moduta-ai-demo`로 진행합니다.

| 지역 | bundleVersion | stationId | stationNo | centerId | capacity |
|---|---|---|---|---|---|
| 서울 | demo-001 | svc-001 | 101 | center-001 | 20 |
| 대전 | demo-002 | svc-002 | ST0003 | center-002 | 20 |

아래 절차에서 실자료를 대조할 때는 시험 전용 ID를 백엔드 CSV와 임의로 혼용하지 않습니다. 본문 예시의 시각과 버전은 실행할 회차와 준비 응답에 맞게 바꿉니다.

1. AI팀은 이미지 위치와 태그, 실행·종료 명령, 포트와 환경변수 예시, 시험 요청 및 기대 결과를 함께 전달합니다. 시험용 토큰은 비공개로 전달하고 실행 시 주입합니다. 이미지와 저장소에 토큰·AWS 자격증명을 넣지 않습니다.
2. 백엔드는 호스트의 8000번 포트를 컨테이너에 연결한 경우 같은 PC에서 `http://127.0.0.1:8000`을 사용합니다. Prediction도 컨테이너에서 실행하면 같은 Docker 네트워크의 추론 서비스 이름과 포트를 사용합니다.
3. 서울·대전 각각 `GET /readyz/{tenantId}`와 세 POST를 확인합니다. 시험 기록에 이미지 태그, 기준판, `bundleVersion`, 실제 모델별 `version`과 `truckPolicy`를 남깁니다. `RULE`로 통과한 결과는 T 모델 검증에서 제외합니다.

시험용 모델이 준비되지 않아 고정 응답을 사용한 경우에는 통신·형식 검증만 완료로 표시합니다. 실제 모델 로딩 및 추론, 정책 성능 평가는 별도로 기록합니다.

#### AWS 공용 환경

```powershell
docker build -f Dockerfile.split --target production -t moduta-ai:split .
```

두 토큰 해시에 더해 `MODUTA_MODEL_BUCKET`을 설정하고 Pod 역할로 읽기만 허용합니다. 로컬에서 승인 묶음을 검사할 때는 버킷 대신 읽기 전용 마운트 경로를 `MODUTA_BUNDLE_ROOT`로 지정합니다. 두 설정은 동시에 사용할 수 없습니다. 단일 프로세스로 실행하며 준비 조회는 지역별 인증이 필요합니다. `/healthz`는 기동 상태만 확인합니다.



운영용 이미지에는 서버 코드와 실행 의존성을 담고, AI 서버가 S3의 지역별 `models/{region}/active.json`이 가리키는 승인 모델과 `stations/{tenantId}/{YYYY-MM-DD}.csv` 기준판을 읽습니다. 백엔드에 모델 파일이나 모델 버킷 접근 키를 전달하지 않습니다. EKS 내부 Prediction은 `http://ai-inference.ai:8000`을 사용합니다. 개발 PC에서 접속하려면 인프라팀과 승인된 접속 경로를 먼저 확인합니다.

### 대여소 변경일 기준판 적용

- `active.json`의 `stations`는 승인 당시의 검산용 기준판입니다. 이 파일과 해시를 보존합니다. 분리 API는 그 이후 날짜의 전체 CSV를 별도로 읽어 서비스 ID 매핑, 거치대 수, 센터와 주변 대여소 관계를 갱신합니다. CSV만 바뀌면 `bundleVersion`과 개별 모델 버전은 유지됩니다.
- 모델 교체 시 현재 회차의 기준판에서 기존 모델이 지원하던 서비스 ID를 비교합니다. 유효한 대여소가 후보 모델의 지원 목록에서 빠지면 교체를 거절하고 기존 묶음으로 예측·마일리지·트럭 응답을 유지합니다. CSV에서 삭제된 지점이나 공개 번호 누락·중복, 센터 누락으로 연결할 수 없는 지점은 비교에서 제외합니다. 최초 기동 시에는 연결 가능한 지점이 있으면 미지원 지점만 보류합니다.
- KST 기준으로 S3가 03:50:00까지 기록한 파일은 해당 날짜 04:00 회차부터, 마감 후 파일은 다음 날 04:00 회차부터 적용할 수 있습니다. 파일명 날짜와 실제 게시 시점 모두 적용 가능한 사본 중 날짜가 가장 최근인 파일을 사용합니다. 변경이 없는 날에도 직전 유효 사본을 사용합니다.
- 적용 기준은 요청의 `baseTime`입니다. 03:58에 호출해도 04:00 요청에는 새 사본을, 03:50 지연 요청에는 이전 사본을 씁니다. 준비 상태는 현재 선행 호출 회차를 기준으로 합니다. 지역·모델별로 적용일의 첫 조회에서 확인하고 성공한 결과를 재사용합니다. 로컬 시험 폴더는 파일명 날짜에 제시간에 게시된 것으로 간주합니다.
- S3 역할에는 모델과 기준판 읽기 외에 `stations/001/`, `stations/002/` 범위의 `s3:ListBucket`이 필요합니다. 목록의 ETag와 읽은 객체가 일치해야 합니다. 일별 CSV는 전체 사본으로 새 날짜에 게시하고 덮어쓰거나 삭제하지 않습니다. 목록·파일 확인 실패, 손상 또는 매핑 가능한 지점이 없는 경우 해당 지역의 해당 회차는 503으로 보류하고 다음 조회에서 재확인합니다.

### 배포 전 역할 분담

아래 항목은 분리 API 시험 전 점검 목록입니다. 기존 v1과 통합 v2의 OpenAPI·예시를 유지합니다. [분리형 OpenAPI](openapi-split.json)와 [자동 대조하는 계약 예시 6건](examples-split.json)은 별도입니다.

| 담당 | 배포 전 확인 사항 |
|---|---|
| AI | 통합형 호출을 세 경로로 분리하고 인증·순번 검사를 맞춥니다. 매 10분마다 120분 전망까지 반환합니다. 예산 입력을 제거한 24열 E0-A를 연결합니다. 구 26열 가중치 재사용을 차단하고 새 모델로 검증합니다. |
| Prediction | 세 요청에 같은 관측을 사용하고 요청별 저장·발행을 분리합니다. 계획 ID와 버전 문자열은 백엔드 저장 한도 40자에 맞춰 AI가 발급한 값을 그대로 저장합니다. |
| Mileage | 원본 제안액·시민 표시액·실제 승인액을 구분하고 예산 소진과 중복 지급을 차단합니다. |
| FieldOps | 목표 재고를 신규 작업량으로 환산하고 기존 작업 보호, 긴급 수거, 규칙 복귀를 검증합니다. |

전환 전 서버에서는 예산을 생략하면 마일리지 결과가 보류될 수 있습니다. 연동 시험은 양쪽이 같은 계약을 적용한 뒤 진행하며 임의의 예산 값을 넣어 우회하지 않습니다.

### 서울·대전 공통 인수 사례

- [ ] 동일 회차 세 API를 병렬 호출하고 한 API만 시간 초과시켜 나머지 두 결과가 정상 발행되는지 확인합니다.
- [ ] 08:30 회차에서 08:28 직전까지 집계된 대여소 재고는 허용하고 08:28 정각에 수신한 센터 현황은 제외합니다.
- [ ] 센터 소속 변경·거치대 수 불일치·미등록 지점을 함께 보내 나머지 지점 결과가 유지되는지 확인합니다.
- [ ] 전 지점 목표가 보류돼도 재고 기준을 별도 저장하고 30분 연속 실패 시 경보가 발생하는지 확인합니다.
- [ ] 정상 전환 후 9분 59초와 10분 정각에 직전 버전 수락 여부를 확인하고 철회 판본은 즉시 거절합니다.
- [ ] 정상 재고 0과 미확인, 0P와 보류, 운행 0대와 현황 미수신을 각각 구분합니다.
- [ ] 트럭 현황만 미수신으로 바꿔도 동일한 E0-A 입력에서 마일리지 제안이 유지되는지 확인합니다.
- [ ] 같은 100P 제안을 두고 Mileage의 잔액만 바꿔 표시·승인 차이와 중복 지급 차단을 확인합니다.
- [ ] 08:00 계획의 ID·재고 범위·10:00 만료가 08:10 갱신에도 유지되고, 10:00에는 새 계획을 받는지 확인합니다.
- [ ] 목표 미수신·만료, 유효한 `NONE`, T의 0% 선택, 규칙 적용을 구분하고 기배정량을 중복 차감하지 않는지 확인합니다.
- [ ] 응답 순서 역전·중복 도착·배포 버전 불일치 시 이전 결과가 최신 결과를 덮어쓰지 않는지 확인합니다.
