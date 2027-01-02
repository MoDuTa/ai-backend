# 추론 서버 아키텍처

[문서 목차](../README.md) · [분리형 실행과 준비물](prediction-v2.md#시험-환경과-준비물) · [분리 API 전환 작업](#분리-api-전환-작업) · [근거 기록 규칙](../README.md#근거-기록-규칙)

[서비스 기능](../requirements/ai-service.md) · [API 명세와 요청 예시](api.md) · [장애 대응](../operations/runbook.md)

[서비스 경계와 배포 목표](#서비스-경계와-배포-목표) · [지정일 추론과 두 계획 유형](#지정일-추론과-두-계획-유형) · [FieldOps 연동 시험과 실패 처리](#fieldops-연동-시험과-실패-처리)

## 서비스 경계와 배포 목표

Prediction이 같은 지자체의 대여소와 센터 현황을 묶어 10분마다 호출합니다. AI가 회차별 예측과 정책을 계산하고 Prediction이 결과를 저장합니다. FieldOps는 대여소별 목표를 받아 차량 방문 순서와 작업량을 정합니다. Mileage는 실제 거래 조건과 승인액을 검증합니다.

| 구분 | 책임과 확인 범위 |
|---|---|
| 개발·학습 | NiceGUI와 PC Worker가 월별 데이터에서 모델을 학습합니다. 실험 기록을 운영 모델로 자동 승격하지 않습니다. |
| 코드 기준 | `develop`의 FastAPI 요청 검증, 지정일 서울 모델 및 고정 피처로 로컬 검증하는 경로입니다. |
| 운영 기준 | [Prediction과의 v1 계약](api.md#요청과-응답-계약)을 유지합니다. 운영 서버의 기동과 지역 선택을 분리했습니다. 실제 모델은 [지정일 검증](#지정일-추론과-두-계획-유형)에서 연결할 수 있습니다. |
| 운영 목표 | EKS의 `ai` 네임스페이스와 내부 Service `ai-inference.ai:8000`을 사용합니다. 호출자 인증, 소속 지역 검증, 대전 실추론과 실시간 피처 생성은 배포 검증 대상으로 남깁니다. |

### 서버 실행 경로

운영 실행기 `python -m ai_backend.inference.server`는 기본으로 v1을 사용합니다. [호출 경로와 실행 모드](api.md)를 양쪽에서 확인하세요. 분리형 연동에는 `--mode split`과 분리 요청을 보내는 Prediction이 필요합니다. 아래 기동 예시와 26열 정책은 v1 기준입니다.

| 목적 | 진입점 | 정상 형식의 요청을 받으면 |
|---|---|---|
| v1 계약 확인 | `ai_backend.api.main:app` | 모델이 없어도 200과 전 지점 미지원 결과를 반환합니다. |
| 서울 지정일 검증 | `python -m ai_backend.api.seoul` | [날짜와 로컬 자료](#서울-full_plan-로컬-검증)를 지정하여 예측을 대조합니다. |
| 운영 서버 기동 확인 | [`python -m ai_backend.inference.server`](../../src/ai_backend/inference/server.py) | 호출자를 인증한 뒤 해당 지역 추론기가 없으면 503입니다. 다른 지역이나 검증용 모델로 대체하지 않습니다. |

[백엔드의 AI 전용 토큰 규격](https://github.com/MoDuTa/backend/blob/2abea69d9f24ae0d4e189f7e0577ab8c5461dfea/docs/백엔드_디렉터리_설계.md)에 따라 각 지역의 Prediction은 해당 지역 전용 토큰을 보관합니다. AI 서버에는 아래 **해시만 프로세스 환경변수로 주입**합니다. 서버가 `.env` 파일을 자동으로 읽지 않습니다.

| 자격 | 환경변수 |
|---|---|
| 서울 `prediction.region-001` | `MODUTA_AI_TOKEN_SHA256_001` |
| 대전 `prediction.region-002` | `MODUTA_AI_TOKEN_SHA256_002` |

두 값 모두 공백이나 줄바꿈 없는 소문자 64자리 SHA-256 16진수여야 합니다. 누락·형식 오류·동일 해시는 모델을 열기 전에 기동을 중단합니다. 앱 생성 시 읽으므로 교체 후에는 프로세스를 재시작합니다. 설정 이름은 AI 서버 기준이며 배포 환경의 주입 설정을 인프라팀과 대조합니다.

저장소 루트의 PowerShell에서 두 변수를 설정한 후 실행합니다. `--isolated`는 기존 학습 가상환경을 그대로 유지합니다.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv run --isolated --locked --only-group inference python -m ai_backend.inference.server --host 127.0.0.1 --port 8000
```

기본 주소는 `127.0.0.1:8000`입니다. [로컬 API 문서](http://127.0.0.1:8000/docs)에서 [예시](examples.json)의 `full.request`를 서울 `001`에 보냅니다. [인증 헤더](api.md#내부-호출-인증) 없이 호출하면 401, 유효한 서울 자격으로 대전 URL을 호출하면 403, 서울 URL에 정상 호출하더라도 모델이 준비되지 않으면 503입니다. 로컬 검증에는 시험용 토큰만 사용합니다. 기존 Docker 이미지는 서울 검증 경로를 유지합니다.

[`create_server(open_predictors=...)`](../../src/ai_backend/inference/server.py)는 앱 시작 시 비동기 컨텍스트 관리자를 한 번 열어 `seoul`·`daejeon`별 추론 함수를 받고 종료 시 반납합니다. 각 함수는 검증된 v1 요청을 받아 응답 사전을 반환합니다. [회귀 검사](../../tests/test_inference_server.py)는 두 지역 라우팅, 입력·출력 검증, 자원 해제와 학습 모듈 의존성을 확인합니다.

### 운영 추론 경로

배포 목표는 같은 저장소에서 학습 플랫폼과 추론 이미지를 따로 빌드하고 CPU에서 두 지역을 처리하는 것입니다. NiceGUI, Prefect, MLflow, Drive 동기화 폴더와 학습 실행기는 요청 경로에서 제외합니다.

```text
Prediction → api/ (인증·v1 요청 검사) → inference/ (지역·회차별 입력 구성)
                                      ├─ 모델 C → 누적 수요·재고 전망
                                      ├─ E0-A → 마일리지 제안
                                      └─ 규칙 → 재고 기준·트럭 목표
Prediction ← api/ (v1 응답 검사)      ← 세 결과를 대여소 ID로 결합
```

- **HTTP 경계**는 기존 [FastAPI 앱 팩터리](../../src/ai_backend/api/main.py)와 [응답 검증기](../../src/ai_backend/api/prediction_output.py)를 재사용합니다. 새 `inference/` 모듈은 인증된 지자체에 해당하는 모델·변환기만 선택합니다. 다른 지역의 모델로 대체하지 않습니다.
- **수요 예측**은 학습 때 확정한 열 순서·범주 변환을 재사용합니다. 정적 관계와 날씨 등 시점별 외부 자료에 마감 시점의 최근 실적을 결합합니다. 120분 모델 C의 대여·반납 6개 출력을 구간별로 계산하고 v1 응답에는 요청별 누적값을 담습니다. 배포 전 피처마다 공급처·관측 가능 시각·결측 처리를 검증합니다.
- **정책 계산**의 첫 후보는 두 지역 모두 26열·5행동 E0-A와 규칙 기반 트럭 목표입니다. E0-A에 예측값·트럭 정보를 넣지 않습니다. 독립형 구현의 규칙 경로는 적용 월 이전 과거 평균과 재고 기준·차량 현황을 사용합니다. 운영에서는 모델 C의 시민용 예측값과 규칙용 재고 기준의 출처를 각각 기록합니다. 실제 경로와 작업 확정은 FieldOps가 맡습니다. 독립 계산의 일부만 성공하면 [v1 제공 조건](api.md#독립형-정책과-v1의-호환-조건)을 적용합니다.

### 학습 PC에서 배포 후보 생성

지역과 모델 종류별로 [패키지 생성기](../../src/ai_backend/inference/package.py)를 한 번씩 실행합니다. 아래 경로와 판본은 예시입니다. 팀이 검증한 입력만 사용하고 원본의 공유 제한은 유지합니다.

```powershell
uv run --locked python -m ai_backend.inference.package --region seoul --kind forecast --source data/selected/forecast --version c-001 --output-dir data/deployment
uv run --locked --group rl python -m ai_backend.inference.package --region seoul --kind mileage --source data/selected/mileage --version e0a-001 --output-dir data/deployment
```

| 종류 | 입력 조건 | 출력 위치와 보존 정보 |
|---|---|---|
| `forecast` | 모델 C 실행 폴더 또는 그 안의 `artifacts/`. 120분 6개 파일과 타깃별 학습 체크섬이 필요합니다. | `models/seoul/forecast/c-001/`에 모델 6개, 실행 ID, 구간, 피처 순서와 범주 변환을 저장합니다. `model-c-120m-v1`은 실시간 입력용으로 월별 피처 파일을 포함하지 않습니다. |
| `mileage` | 공유 가능한 E0-A 본 실험의 `manifest.json`과 `policy.pt`. [26열·5행동 판본](../../src/ai_backend/inference/package_e0a.py), 2분 선행 관측, 정규화 통계와 가중치를 검사합니다. | `models/seoul/policy/mileage/e0a-001/`에 정책 가중치와 대여소·센터 순서, 입력 변환, 행동 판본, 정규화 정보와 학습 근거 해시를 보존합니다. 학습 재개 파일은 제외합니다. |

대전은 두 명령 모두 `--region daejeon`과 대전 원본을 지정합니다. 판본은 영숫자로 시작하며 영숫자·붙임표·밑줄로 최대 40자입니다. 이미 있는 판본은 덮어쓰지 않습니다. 두 입력 모두 `local_only`가 명시적으로 `false`여야 합니다. 학습 재개용 로컬 전용 체크포인트는 그대로 배포할 수 없습니다. 현재 브랜치에는 해당 체크포인트를 공유 가능한 E0-A 산출물로 승인·변환하는 절차가 없습니다.

v1 마일리지 패키지는 기존 26열 E0-A의 체크포인트 형식 2만 받습니다. 분리 API는 24열 E0-A와 T에 공통 체크포인트 검사를 적용합니다. 형식 3에서는 날짜별 차량 입력과 배차 기록이 일치해야 합니다. 분리 API 데모는 기본 배차 설정을 사용하며 OR-Tools 판본을 `synthetic`으로 표기합니다.

생성기는 복사본을 원본 체크섬과 대조합니다. 모델 C는 LightGBM·XGBoost·CatBoost·Random Forest의 기존 평가 경로로 각 파일을 다시 열어 합성 입력 한 행을 예측합니다. [생성 회귀 검사](../../tests/test_inference_package.py)는 지역 혼입, 손상, 입력 순서 오류와 로컬 전용 자료의 차단을 확인합니다. 이 검사는 운영 피처 공급이나 모델 성능을 보증하지 않습니다.

완료된 폴더의 `manifest.json`에는 지역·판본, 원본 명세 해시와 파일명별 `sha256`이 들어갑니다. `COMPLETE`와 명령 출력에는 **배포 명세 파일 자체의 SHA-256**이 기록됩니다. 승인할 때 이 값을 따로 보관해 수신 측에서 대조합니다. 이 단계에서는 로컬에 후보만 만들며 S3 게시, 운영 승인과 서버 모델 전환은 수행하지 않습니다.

### 모델 공급과 장애 격리

새 조합을 활성화하기 전에 요청 처리와 같은 지역별 피처 목록으로 모델 C의 입력을 검사합니다. 변환할 수 없는 열이 있으면 해당 조합을 채택하지 않습니다. 기존 판본이 유효하면 계속 사용하고, 없으면 해당 지역은 준비되지 않은 상태로 남습니다. 지원하는 날씨·평소 실적 등의 일시적인 자료 누락은 요청 시 별도로 판정합니다.

승인 담당자는 [배포 후보](#학습-pc에서-배포-후보-생성)의 파일과 명세, `COMPLETE`를 S3의 같은 상대 경로에 게시한 뒤 마지막으로 `models/{region}/active.json`을 갱신합니다. `region`은 서울 `seoul` 또는 대전 `daejeon`입니다. [대여소 CSV](api.md#대여소-기준판과-번호-변환)는 Prediction이 공급합니다. 실제 버킷과 접근 권한은 인프라팀과 확정해야 합니다.

아래는 서울 승인 일정의 형식 예시입니다. 두 해시는 각 패키지 생성기가 출력한 배포 명세의 SHA-256으로 바꿉니다. 운영 승인 기록과 대상 파일을 대조한 이후에만 게시합니다.

```json
{
  "format": "inference-v1",
  "tenantId": "001",
  "region": "seoul",
  "releases": [{
    "version": "seoul-r1",
    "approved": true,
    "validFrom": "2027-01-09T08:00:00+09:00",
    "validUntil": "2027-01-10T08:00:00+09:00",
    "forecast": {"version": "c-001", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "mileage": {"version": "e0a-001", "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}
  }]
}
```

인증 해시와 AWS 실행 역할을 설정하고 아래와 같이 시작합니다. `MODUTA_MODEL_BUCKET`에는 버킷 이름만 지정합니다. 클라이언트는 boto3의 기본 자격 증명과 리전 설정을 사용합니다. 승인 일정·패키지·대여소 CSV에는 `s3:GetObject`가 필요합니다. 변경일 파일을 찾는 `ListObjectsV2`에 대해서는 버킷의 `s3:ListBucket` 권한을 `stations/001/`, `stations/002/` 두 접두어로 한정합니다. 쓰기 권한은 사용하지 않습니다. 버킷을 지정하지 않으면 기존 기동 검증 경로가 유지됩니다.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:MODUTA_MODEL_BUCKET = '실제-버킷명으로-교체'
uv run --isolated --locked --only-group inference-s3 --only-group rl python -m ai_backend.inference.server
```

- [지역별 갱신기](../../src/ai_backend/inference/releases.py)는 기동 직후와 각 검사 종료 60초 후에 독립적으로 일정을 조회합니다. 연결 2초·읽기 5초와 SDK 총 2회 시도를 설정합니다. HTTP 요청은 S3를 기다리지 않습니다.
- 같은 주기에 [대여소 기준판](api.md#대여소-기준판과-번호-변환) 목록도 확인합니다. 조회한 ETag로 조건부 다운로드하며 기준판당 16 MiB, 지역당 적용일 기준 최근 3개까지 메모리에 둡니다. 파일 날짜와 S3 최종 수정 시각을 모두 확인합니다. 한국 시간 03:50을 넘긴 게시분은 빨라도 다음 날 04시부터 적용하고 이전 날짜의 늦은 파일로 최신 기준판을 되돌리지 않습니다.
- 서비스 센터 ID와 정책 센터 ID가 다르면 해당 `releases[]` 항목에 `"centerMap": {"north": "C01", "south": "C02"}`처럼 전체 대응표를 넣습니다. 값은 정책에 등록된 센터와 일대일이어야 합니다. 생략 시 정책에 같은 ID가 존재하는 경우만 연결합니다. 센터 매핑을 바꾸면 새 승인 판본을 사용합니다.
- [패키지 복원](../../src/ai_backend/inference/artifacts.py)은 승인 해시와 완료 표시, 명세·실제 파일 체크섬을 대조합니다. 일정 16 KiB, 명세 16 MiB, 회귀 모델 각 256 MiB, 정책 8 MiB까지 지원합니다. 여섯 회귀 모델의 합성 입력 시험과 E0-A 상태·정규화 검사를 모두 통과해야 한 조합으로 채택합니다. 임시 사본은 복원 후 삭제합니다.
- 일정은 적용 시각 오름차순으로 1~2건을 둡니다. 재기동 때 직전 판본도 복구하려면 두 건을 함께 게시합니다. 한국 시간 10분 경계에서 `validFrom ≤ baseTime < validUntil`을 적용합니다. 겹치면 준비된 최신 시작 시각을 우선하며 전환 후 그 판본이 만료되면 구판으로 자동 복귀하지 않습니다.
- 프로세스별로 지역당 두 조합을 메모리에 보관하고 같은 모델은 재사용합니다. 현재 회차에 고정한 판본과 다음 회차에 적용할 최신 판본을 우선 보관합니다. 전환 시각이 모두 미래라면 가장 이른 전환을 준비합니다. 교체된 판본이 만료되면 이전 판본이 자동으로 다시 선택되지 않도록 만료 경계를 유지합니다. 최근 144개 요청 회차는 최초 선택에 고정하며 이미 교체되어 복원할 수 없는 고정 판본은 503으로 처리합니다. [장애 복구와 롤백](../operations/runbook.md#추론-모델-복구)을 참고하세요.

기본 서버는 번호가 변환된 요청과 해당 회차의 `Bundle`로 [수요 예측](#서울대전-수요-예측)을 실행합니다. `bundle.stations`에는 기준 파일 날짜·SHA-256·서비스 ID별 원본 행이 들어 있습니다. 검증용으로 전체 추론 함수를 교체할 때는 `create_server(infer=...)`를 사용합니다. 아래 사항은 최종 운영 검증 기준입니다.

1. 시작 또는 판본 전환 시 지역·모델·전처리·정규화·입력 순서·체크섬과 기준 응답을 검사합니다. [버전 이력](../operations/model-versions.md)에 이미지와 모델 조합을 남깁니다.
2. 검사를 통과한 묶음을 메모리에 올립니다. 요청 도중 판본을 교체하지 않습니다. 같은 회차의 재시도와 다른 Pod에서도 같은 모델·기준판을 고르도록 적용 시각과 판본을 함께 고정합니다.
3. 전환 실패 시 해당 회차에 유효한 직전 정상 묶음만 유지합니다. 사용할 묶음이 없는 지역은 503으로 처리하고 정상 지역은 계속 제공합니다. 프로세스 생존과 지역별 모델 준비 상태를 따로 점검합니다.
4. 호출 기록에는 요청 ID·지역·회차·판본·처리시간·제공률·보류 사유를 남깁니다. 인증값과 요청 전체를 기록하지 않습니다. Prediction이 결과 저장과 중복 발행 방지를 담당하므로 AI 전용 이력 DB를 두지 않습니다.

### 상태 점검과 운영 로그

[생존 및 준비 점검](api.md#운영-상태-점검)은 운영 프로세스마다 독립적입니다. 준비 점검은 한국 시각에 2분을 더한 뒤 직전 10분 경계로 내립니다. 예측 요청과 동일한 모델 유효기간과 CSV 적용일을 사용하며 이미 선택한 회차의 판본을 존중합니다. 점검으로 새 회차를 고정하거나 이전 회차 기록을 밀어내지 않습니다. 완성된 추론기를 직접 주입하는 테스트에서는 수명 주기 안의 등록 여부로 판단합니다.

운영 CLI는 예측 요청 시도마다 `event=prediction`인 JSON 한 줄을 남깁니다. 재시도는 별도 시도로 기록하고, 동일 요청을 집계할 때는 지역·회차·순번·요청 ID로 묶습니다. 상태 점검은 이 통계에서 제외합니다.

| 기록 | 의미 |
|---|---|
| `region`, `httpStatus`, `durationMs` | 경로의 지원 지역과 HTTP 상태, 인증 시작부터 응답을 ASGI로 보낼 때까지의 경과 시간입니다. 클라이언트 재시도 대기 시간은 제외합니다. |
| `traceId`, `requestId`, `baseTime`, `policySeq`, `planType` | 인증·권한 확인 뒤 추적 번호를, 입력 검증 뒤 요청 ID와 회차를 기록합니다. 두 ID는 각각 앞 128자까지입니다. |
| `releaseVersion`, `forecastVersion`, `policyVersion` | 선택한 배포 조합과 검증된 Python 응답 모델에 보존된 원본 판본입니다. |
| `stationCount`, `predictionCount`, `policyCount` | 원 요청 대여소 수와 예측·정책 제공 지점 수입니다. `predictionRate`와 `policyRate`의 분모는 매핑 실패를 포함한 요청 전체입니다. 0곳이면 비율은 `null`이고 오류 응답에서는 제공률을 계산하지 않습니다. |
| `unmappedCount`, `featureExcluded`, `nonFiniteCount` | 번호·센터 매핑 실패 수, 피처 제외 사유별 수, 유한하지 않은 수요 예측 지점 수입니다. |
| `mileageStatus`, `mileageCount`, `truckStatus`, `truckExcluded` | 두 정책의 계산 상태, 마일리지 제안 수와 차량 목표 제외 사유별 수입니다. 두 정책의 중간 결과와 실제 제공 건수는 다를 수 있습니다. |
| `errorCode`, `stage` | 실패한 HTTP 시도에서 오류 코드와 마지막 처리 단계를 남깁니다. 단계에 도달하지 않은 항목은 생략합니다. |

인증 토큰, 요청·응답 본문, 대여소별 원시 자료, 예외 메시지는 요약에 넣지 않습니다. [서버 검사](../../tests/test_inference_server.py)와 [정책 검사](../../tests/test_inference_mileage.py)에서 동시 요청 격리와 부분 제공률을 확인합니다.

### 실시간 지도학습 피처

06번 ID 변환 뒤 추론 함수에서 [`build_features(request, bundle, sources)`](../../src/ai_backend/inference/features.py)를 호출합니다. 결과는 배포 명세의 `feature_columns` 순서대로 만든 Arrow `RecordBatch`와 행별 공개 번호, 제외 사유, 외부 자료 판본입니다. 08번 회귀 결과는 반환된 `station_numbers`와 결합합니다. 입력 요청의 배열 순서에 의존하지 않습니다.

| 입력 | 기준과 공급 방식 |
|---|---|
| 요청과 달력 | 한국 시간 적용 시각 T의 ISO 요일(월요일 1), 슬롯 0~143, 월·계절·주말을 계산합니다. 서울 거치대 수는 요청의 `capacity`입니다. 최근 대여·반납은 각각 10·30·60분 누적값으로 쓰며 0과 null을 유지합니다. |
| 대여소 | `stations[공개 번호]`에 격자 nx·ny, 선택한 고도와 대전 전월 기준 `model_station_id`를 제공합니다. 대전 학습 ID와 서비스 ID를 혼용하지 않습니다. |
| 공휴일 | `holidays[적용일]`에 해당 날짜의 공휴일 이름 목록을 둡니다. 평일·주말 중 공휴일이 아닌 날은 빈 튜플입니다. 날짜 자체가 없으면 미수신입니다. |
| 날씨·기압 | `weather[nx, ny, 관측 시각]`, `pressure[관측 시각]`을 사용합니다. 학습과 같이 T를 정시로 내리고 1시간을 뺍니다. 00:00 적용은 전날 23시 실황입니다. 보정이 필요한 관측값은 공급자가 학습과 같은 보정 절차를 적용해야 합니다. |
| 평소 이용량 | `profiles[공개 번호, ISO 요일, 슬롯]`에서 적용 월 이전 자료로 만든 평균·순유입을 조회합니다. 서울 P-F와 대전 B v2의 구간·표본 피처를 구분합니다. |
| 이웃 | `neighbors[방식, 방향][공개 번호]`에 기본 이웃 번호 튜플을 둡니다. sd·od는 both, dc는 rental·return입니다. 같은 회차의 실적만 합산하며 유효 이웃이 없으면 합계는 결측입니다. |
| 서울 T4·N-D | `history[공개 번호]`에 T−2분 직전 1시간을 10분씩 나눈 `Usage` 6개를 시간순으로 제공합니다. 요청의 누적값과 대조하며 실적이 있었던 칸 수를 누적값만으로 추정하지 않습니다. |

외부 입력이 필요하면 공급자가 위 색인을 `FeatureInputs`로 묶어 전달합니다. `region`, `base_time`, `station_sha256`은 해당 지역·회차·CSV와 같아야 합니다. 자료 판본 `version`과 가장 늦은 수신 시각 `available_at`을 기록합니다. 관측 마감 T−2분 이후의 자료는 사용하지 않습니다. 요청 처리 중에 Drive, S3나 외부 API에 접속하지 않습니다. 공급 주체·배포 경로와 재시도 시 같은 입력 판본을 제공하는 방식은 협의 중입니다. v1 JSON에 외부 자료를 추가하지 않습니다.

운영 중단, 마감 후 관측, 개별 피처 행 누락과 이력 불일치는 지점별로 기록합니다. 전체 미운영이면 빈 배치를 반환합니다. 지원하지 않는 피처(사용자 정의·교통·행사·유동인구 등), 필수 공급원 누락이나 전 지점 입력 실패는 `MissingFeatures`로 구분합니다. [합성 회귀 검사](../../tests/test_inference_features.py)에서 LightGBM·Random Forest의 저장 범주 코드, CatBoost의 문자열 변환과 XGBoost의 범주 적용 전 원본 값을 기존 평가 SQL과 대조합니다. 실자료 공급과 운영 모델의 예측 일치 검사는 남아 있습니다.

### 서울·대전 수요 예측

기본 CLI는 승인된 지역별 모델 조합과 대여소 기준판이 준비되면 요청에서 구성 가능한 피처로 [모델 C](../../src/ai_backend/inference/forecast.py)를 실행합니다. 날씨·격자·평소 실적 등 추가 입력을 쓰는 모델은 `create_server(feature_provider=...)`에 변환된 요청과 `Bundle`을 받아 `FeatureInputs`를 반환하는 함수를 연결해야 합니다. CLI에 외부 자료 자동 공급은 아직 없습니다. 필수 자료가 없으면 503입니다.

1. 모델을 불러올 때 LightGBM·XGBoost·CatBoost·Random Forest 중 해당 알고리즘의 평가용 변환기를 준비합니다. 같은 모델의 동시 호출은 순서대로 처리합니다.
2. 매 회차 대상 대여소를 한 배치로 묶고 0~30분, 30~60분, 60~120분의 대여·반납을 각각 한 번씩 예측합니다. 여섯 값 중 하나라도 NaN·Inf이면 해당 지점의 예측과 정책만 보류합니다. 타깃 누락·행 수 불일치·전 지점 출력 실패·예측기 장애는 503입니다.
3. 구간별 음수 수요는 0으로 바꾸고 소수점은 유지합니다. 예상 재고는 관측 정상 재고에 누적 반납을 더하고 누적 대여를 뺀 값입니다. 음수 전망은 부족 규모를 나타냅니다. `FULL_PLAN`은 30·60·120분과 유효한 재고 범위를, `TRUCK_TARGETS`는 30·60분 전망만 제공합니다.
4. [E0-A 제안](#e0-a-마일리지-추론)과 [규칙 배차](#규칙-기반-트럭-목표)를 각각 계산하고 [회차별 응답](#통합-응답과-유효기간)에서 대여소 번호와 담당 센터로 결합합니다.

[패키지 검사](../../tests/test_inference_package.py)는 합성 자료로 학습한 네 알고리즘의 복원 결과를 확인합니다. [서버 검사](../../tests/test_inference_server.py)는 두 지역·계획 유형에서 ID 복원, 누적값, 장애 처리를 검증합니다. 운영 선정 모델과 실제 S3·Prediction 연동은 별도 검증 대상입니다.

### E0-A 마일리지 추론

서울·대전 모두 [정책 추론 함수](../../src/ai_backend/inference/mileage.py)의 입력은 번호를 변환한 요청과 승인된 지역별 모델 조합, 외부 입력 공급자입니다. `create_server(mileage_provider=...)`에 요청과 `Bundle`을 받아 `MileageInputs`를 반환하는 함수를 연결합니다. 지자체·회차·기준판 SHA-256을 대조합니다. 공급자는 해당 기준판의 공개 번호별 거리 후보(`OfferNetwork`)와 회차에 고정한 월 예산을 제공합니다. 대여소 누락과 좌표 결측은 공급 단계에서 구분합니다. 예산 공급 경로는 협의 중이며 기본 CLI는 예산을 임의로 생성하지 않습니다.

| 단계 | 계산 기준 |
|---|---|
| 관측 마감 | 정책 적용 시각 T에서 2분을 뺀 시각까지의 관측을 사용합니다. 초기 검증에서는 직전 10분 이내(시작 제외, 마감 포함) 재고와 예산을 사용하고 예산 수신도 마감 이하여야 합니다. 월은 T의 한국 달력 기준입니다. 신선도는 백엔드와 최종 협의합니다. |
| 지점 18열 | 학습 슬롯 순서로 운영 중이고 센터가 연결된 지점의 정상 재고·거치대·거치율·고갈, 최근 10·30·60분 대여·반납과 구간별 유효성, 시간·요일·주말·적용일의 공휴일을 구성합니다. 한쪽 실적만 누락돼도 해당 구간의 두 값과 마스크를 0으로 둡니다. |
| 운영 달력 | 모델 C의 선택 열과 관계없이 E0-A는 `feature_provider`가 관측 마감까지 확보한 `holidays[적용일]`을 씁니다. 학습 명세의 공휴일은 학습 이력으로만 보존합니다. 빈 튜플은 비공휴일이며 날짜 누락 시 `missing_calendar`로 정책을 보류합니다. 공휴일 입력이 필요 없는 모델 C의 예측은 유지합니다. |
| 이웃 6열 | 위치와 관측이 유효한 300m 이내 후보를 거리·번호 순으로 최대 3곳 선택합니다. 개수·최단거리·평균 거치율·고갈 수·30분 대여 및 반납 합계의 log1p를 넣습니다. 이웃 실적이 불완전하면 두 합계 열은 −1이고 이웃이 없으면 여섯 열은 0입니다. |
| 예산 2열 | 월 잔액 비율과 월 잔여 시간 비율을 사용합니다. 월이 다르거나 미배정·미수신·시각 오류이면 제안을 보류합니다. 한도가 양수이고 잔액이 0이면 소진 상태로 추론합니다. |
| 행동 | 저장한 유효성 조건과 정규화 통계를 적용합니다. 지점별 표현에 소속 센터의 활성 지점 평균을 붙이고 CPU에서 다섯 행동 중 최고 점수를 선택합니다. 수요 전망·트럭 정보는 입력에 포함하지 않습니다. |

`predict_mileage`는 모델·예산 판본과 상태, 지점별 원 제안(`original`)과 표시 후보(`display`)를 반환합니다. 대여·반납의 활성 여부와 0·100·200P를 구분하며 잔액이 제안액보다 적으면 표시 후보만 0P로 둡니다. 잔액을 예약하거나 차감하지 않습니다. 실제 승인은 Mileage가 담당합니다. 공급자·정책 오류 시 수요 예측을 유지합니다. 현재 v1 응답은 표시 후보를 사용합니다. 원 제안액과 표시액 중 운영에서 전달할 값은 Prediction·Mileage와 확정해야 합니다.

[정책 검사](../../tests/test_inference_mileage.py)와 [패키지 복원 검사](../../tests/test_inference_package.py)는 합성 자료를 사용합니다. 실제 월 예산·거리 공급과 선정 가중치, 표시액 계약과 FieldOps 통합은 별도 검증 대상입니다.

### 규칙 기반 트럭 목표

서울·대전 공통으로 [규칙 목표 계산](../../src/ai_backend/inference/truck.py)은 센터별로 대여소의 배치·수거·미개입, 목표 재고와 최초 권장량을 산출합니다. 차량별 할당과 경로, 근무시간 적용, 보호 작업의 유지·취소는 FieldOps에서 결정합니다.

- **전체 계획**은 `create_server(truck_provider=...)`에 연결한 함수가 번호 변환 후의 요청과 `Bundle`을 받아 `TruckInputs`를 반환합니다. 지자체·회차·대여소 기준판 해시·대상일·판본을 대조합니다. 적용 월 이전의 자료로 만든 10분 평균이 T−2분까지 준비되어야 합니다. 120분 누적 순변화와 양쪽 여유 2대로 산출한 범위를 센터 계획에 넣습니다. 자료가 빠지거나 범위가 성립하지 않으면 해당 기준을 생략하고 모델 C의 시민용 예측은 유지합니다.
- **월초 자정**에는 관측 마감이 전월 23:58입니다. 공통 과거 평균 예측기는 이때 새 월의 평균을 제공하지 않으므로 규칙 기준을 보류합니다. 00:10 회차에 전체 계획을 다시 요청할 수 있습니다.
- **목표 갱신**은 요청의 유효한 `currentPlan`을 재사용합니다. 평균을 다시 읽거나 계획 만료를 연장하지 않습니다. 기본 CLI에는 과거 평균 자동 공급이 없습니다. 공급자를 등록하지 않은 예측 전용 경로의 전체 계획은 기존 모델 C 기준을 유지합니다.
- **계획 출처**는 센터별로 구분합니다. 과거 평균 기준으로 발급한 `rule-`과 소문자 16진수 32자리의 계획만 갱신에 사용합니다. 예측 전용 및 구버전 `plan-` 등 출처가 불명확한 계획은 다음 규칙 기반 `FULL_PLAN`까지 해당 센터의 마일리지와 트럭 목표를 함께 보류합니다. 수요 예측과 다른 센터의 정상 계획은 유지합니다. 전환 시 새 전체 계획을 요청하세요. 이 구분은 Prediction이 보관한 ID와 기준을 그대로 돌려준다는 전제이며 위변조 검증 기능은 없습니다.
- **현황**은 T−2분을 관측 마감으로 사용합니다. 재고는 마감 직전 10분 이내, 센터 현황은 T−10분 초과부터 마감까지 사용합니다. 차량이 0대로 확인되면 미개입입니다. 현황이나 작업 잔량을 모르면 목표를 보류하고 유효한 재고 기준은 유지합니다.
- **수량**은 재고 0대 또는 거치율 400% 이상이면 긴급, 적정 범위를 3대 이상 벗어나면 일반 작업으로 목표 재고까지 이동합니다. 1~2대 이탈은 기존 방문만 유지합니다. 이때 잔량만으로 범위에 도달하지 못하면 목표를 보류합니다. 현재 2대, 목표 10대, 기배정 2대라면 최초 권장량은 8대입니다. 내부 대조용 추가 필요량은 6대이며, 반대 방향 작업 중이거나 도착 임박으로 보호되면 추가 배정을 보류합니다.

[두 지역 규칙 검사](../../tests/test_inference_truck.py)와 [서버 검사](../../tests/test_inference_server.py)는 합성 입력을 사용합니다. 실제 배차 결과는 FieldOps와 대조해야 합니다.

### 통합 응답과 유효기간

`create_server(feature_provider=..., mileage_provider=..., truck_provider=...)`에서 지역별 입력을 연결합니다. [결합 함수](../../src/ai_backend/inference/forecast.py)는 이번 회차의 마일리지와 해당 센터의 규칙 목표가 모두 있는 지점을 찾습니다. [응답 생성기](../../src/ai_backend/api/full_plan.py)는 수요 예측과 트럭 목표의 시각·유효성을 확인하고 두 정책을 함께 넣습니다. 기존 지정일 공동 정책 F와 섞지 않습니다.

| 조건 | v1 응답 |
|---|---|
| 예측과 두 정책 모두 유효 | `rlAvailable=true`, 표시 마일리지와 트럭 목표를 제공합니다. 확인된 0P 및 `NONE`도 포함합니다. |
| 예산 미수신, 센터 현황 누락, 정책 미지원 등 | 해당 대여소는 `rlAvailable=false`, `mileage=null`이고 트럭 목표를 생략합니다. 가능한 예측과 전체 계획의 유효한 재고 기준은 유지합니다. |
| 회차와 판본 | `policyUntil`은 적용 시각에서 10분 뒤입니다. 원본은 모델 C 판본과 E0-A·배차 규칙 조합의 승인 배포판(`release.version`)입니다. 규칙 변경 시 새 배포판을 부여합니다. v1 JSON의 `forecastVersion`과 `policyVersion`에는 [공개 판본 규칙](api.md#3-응답-적용)을 적용합니다. 40자 이하 값과 `null`은 그대로 반환하고, 40자 초과 값은 각각 `ml-`, `rl-`로 시작하는 35자 식별자로 반환합니다. |
| 전체 계획과 갱신 | 08:30 복구 계획은 10:00에 만료됩니다. 09:50 갱신은 같은 `planId`와 기존 재고 기준을 사용하고 10:00부터는 새 전체 계획이 필요합니다. |

지점과 센터를 정렬하고 결합 결과를 반영한 뒤 정책 ID와 전체 계획 ID를 만듭니다. 재시도에는 같은 요청 ID·순번·관측 자료·판본을 사용합니다. [통합 검사](../../tests/test_inference_mileage.py)는 서울·대전의 서비스 ID 복원, 일부 지점 미지원, 순서 변경, 잔액 소진과 만료·복구를 확인합니다. 실제 저장과 발행, 중복 적용 방지는 Prediction이 담당합니다.

### 운영 전 검증

| 시험 | 통과 조건 |
|---|---|
| 서울·대전 동시 호출과 재시도 | 지역별 동일 번호가 섞이지 않고 같은 입력·판본의 로컬 및 HTTP 결정이 일치합니다. 동일 회차 결과는 한 번만 반영합니다. |
| S3 판본 변경과 복구 | 손상 파일·다른 지역 모델을 거부하고 기존 정상 지역을 유지합니다. CSV 적용 경계 전후와 자정 회차를 검사합니다. |
| 실시간 입력과 정책 | 모델별 입력 벡터를 학습 변환 결과와 대조합니다. 예산 미수신·소진, 현황 미수신·차량 0대, 일부 지점 실패를 나눠 검사합니다. |
| 배포 부하 | 두 지역 전체 계획이 겹칠 때 피처·추론·응답 시간, 최대 메모리와 타임아웃을 기록합니다. 30초 이내 정상 응답 및 지연·재시도 시 중복 반영이 없는지 확인합니다. |

## 독립형 배포 제안

아래는 독립형 v2를 위한 배포 제안입니다. 위의 v1 서버는 CSV의 `stationNo`를 사용합니다. 두 버전의 모델 묶음과 대여소 식별자 계약을 대조한 뒤 배포 경로를 확정합니다. 두 서버가 같은 `active.json`을 서로 다른 형식으로 덮어쓰지 않도록 주의합니다.

NiceGUI·학습 Worker는 로컬에 두고 FastAPI CPU 추론 이미지만 ECR에 발행하는 안이다. [기본 앱](../../src/ai_backend/api/main.py)의 형식 응답이나 [서울 지정일 앱](../../src/ai_backend/api/seoul.py)의 F 실행은 두 지역 독립형의 준비 완료를 증명하지 않는다.

1. S3 후보 경로는 `models/{region}/forecast/{version}/`, `models/{region}/policy/mileage/{version}/`, `models/{region}/policy/truck/{version}/`다. `models/{region}/active.json`에서 호환되는 묶음을 가리킨다. 기본 차량 전략은 규칙이며 T 파일은 선택 사항이다. 경로와 읽기 권한은 인프라와 확정한다.
2. 대여소 기준판은 `stations/{tenantId}/{YYYY-MM-DD}.csv`에 최초 및 변경 시 전체본을 올리는 안이다. `stationId,sourceStationId,centerId,changedAt`과 좌표·운영·거치대 출처를 합의한다. 당일 변경도 객체 판본을 보존한다. ID는 문자열로 유지하고 타 지역의 같은 번호와 섞지 않는다. 예측 입력·정규화는 지역·생성 시각·해시로 연결한다.
3. 로딩과 교체는 [버전 관리](../operations/model-versions.md#독립형-정책-버전-제안)를 따른다. 지역별로 기존 정상 묶음을 유지한 채 후보를 검사한다. 서버는 운영 원장을 변경하지 않는다. 호출 인증과 S3 읽기 권한을 분리한다.
4. 1월 6일 목표는 기본 기동·내부 통신이다. 코드 동결 전 두 지역의 실모델 로딩과 부분 장애를 검증한다. AWS 통합 시험에서 동시 요청 시 최대 메모리와 응답시간, 시간 초과·재시도, 잘못된 지역과 이전 판본 복구를 확인한다. 세부 일정은 [인계 목표일](../experiments/plan.md#인계-목표일)에 둔다.

이하 기존 v1의 지정일 실행은 회귀 검증용으로 유지한다.

## 지정일 추론과 두 계획 유형

### 지자체 통합 API 계약

Prediction이 10분마다 `POST /api/v1/tenants/{tenantId}/predict`에 한 지자체의 관측 자료를 보냅니다. AI 추론 API v1.0 검토안과 FieldOps v2.4를 기준으로 합니다. 기본 앱 `ai_backend.api.main:app`은 계약 확인용입니다. 모델을 지정하지 않은 이 앱은 유효한 요청에는 관측 지점별로 `predictionAvailable=false`, `rlAvailable=false`, `predictions=null`, `mileage=null`과 빈 센터 목록을 반환합니다. 테스트 예측값을 실제 응답에 넣지 않습니다.

```powershell
uv run --locked uvicorn ai_backend.api.main:app --host 127.0.0.1 --port 8000
```

[로컬 API 문서](http://127.0.0.1:8000/docs)에서 스키마를 조회합니다. 다른 PowerShell 창에서 다음과 같이 [명세 예시](../../tests/fixtures/prediction_api_v1.json)의 전체 계획 요청을 보낼 수 있습니다.

```powershell
$examples = Get-Content -Raw -Encoding UTF8 tests/fixtures/prediction_api_v1.json | ConvertFrom-Json
$body = $examples.full.request | ConvertTo-Json -Depth 12
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/v1/tenants/001/predict' -ContentType 'application/json' -Body $body
```

- `FULL_PLAN`은 이전 기준을 생략합니다. `TRUCK_TARGETS`는 운행 현황 미수신 센터에도 유효한 `currentPlan`을 요구합니다. 운행 현황과 현재 재고가 실제 0인 경우를 구분합니다.
- [요청 모델](../../src/ai_backend/api/prediction_input.py)의 `snapshot()`이 관측 지점을 ID 순으로 정렬해 엔진에 넘깁니다. [응답 검사](../../src/ai_backend/api/prediction_output.py)는 지점별 소속, 누락·중복, 예측 재고 산식과 행동·금액·유효 기간을 대조한 뒤 요청 순서로 돌려줍니다.
- 추론 구현은 `create_app(predict)`에 주입합니다. 함수는 요청 객체를 받아 명세의 JSON 키를 사용하는 사전을 반환합니다. 미지원과 유효한 미지급·`NONE`은 별개입니다. 일시적 장애는 `ServiceUnavailable`로 알립니다. 검증 오류는 400 또는 422, 추론 실패는 500, 일시적 장애는 503입니다.
- [Docker 실행과 장애·배차 검증](#fieldops-연동-시험과-실패-처리)에서 서울 전역 요청을 재현할 수 있습니다. 로컬 Prediction 대역이 동일 요청을 한 번 재시도하고 실패·중복 회차를 걸러냅니다. 실제 서비스의 인증·영구 저장·발행과 Java 배차는 별도 통합 검증이 필요합니다.
- 센터의 운행 현황이 없거나 기준 시각보다 10분 이상 오래되면 해당 센터의 마일리지와 트럭 목표를 함께 보류합니다. 가능한 수요 예측과 재고 기준은 계속 반환합니다.

#### 서울 FULL_PLAN 로컬 검증

[서울 앱](../../src/ai_backend/api/seoul.py)을 사용하려면 기본 앱을 종료하고 아래 두 방식 중 하나로 실행합니다. `$drive`는 공유 `bike-ai` 경로입니다. 시작할 때 지정일의 예측 자료를 고정하고, 요청을 받으면 해당 시각의 수요와 요청의 현재 재고로 전망과 기준을 계산합니다. 예측기를 바꾸거나 다른 날짜를 검증하려면 앱을 다시 시작합니다.

**과거 평균으로 시작**할 때는 해당 월의 `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet`만 있으면 됩니다. 지도학습 모델과 월별 학습셋 없이도 전체 계획과 목표 갱신 요청을 처리할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor average
```

[과거 평균 보완 방식](../simulation/rebalancing.md#예측기-선택)은 같은 대여소·10분 칸에서 같은 요일, 평일 또는 주말, 전체 요일 순으로 근거를 찾습니다. Python 응답 모델의 원본 판본은 `past-avg-v2/적용일/프로필해시`입니다. 이 값은 40자를 초과하므로 v1 JSON의 `forecastVersion`은 `ml-`로 시작하는 35자 공개 식별자입니다. 전망을 제공한 지점이 없으면 `null`을 반환합니다.

**모델 C로 시작**할 때는 120분 모델 폴더와 해당 월의 입력이 필요합니다. `--drive-root`에는 공유 루트를 지정하세요. 서울 학습셋은 `training_sets/`와 `regions/seoul/training_sets/`를 지원하며 두 폴더가 모두 있으면 `training_sets/`를 우선합니다. 하루 144회분의 수요를 미리 계산합니다. 기존처럼 `--model-c`만 지정해도 됩니다. 모델 로딩에 실패하면 시작을 중지합니다.

```powershell
$model = Join-Path $drive 'models/horizon-120m-v2/lightgbm/run-20261218-135932-cfbfb477'
uv run --locked --group rl python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor model-c --model-c "$model"
```

- 위 주소로 같은 지자체·날짜의 `FULL_PLAN`을 보냅니다. 30·60·120분 값은 기준 시각부터 누적한 대여·반납과 예상 재고입니다. 적정 범위를 산출할 수 있는 지점만 센터 계획에 넣습니다. 08:10에 복구하면 전망은 10:10까지, 재고 기준은 10:00까지 유효합니다.
- 두 예측기 모두 공동 정책을 검증할 때는 `uv run --locked --group rl python`으로 실행하고 명령 끝에 `--policy-f <로컬 F 실행 ID> --validated-centers "data/validated_centers.json"`을 추가합니다. 이때는 대여소 기준판과 수용량 자료도 필요합니다. 매핑 파일은 검증한 대여소 ID와 센터 ID의 문자열 사전입니다. 예를 들어 `{"101":"C01"}`처럼 작성합니다. 두 ID 모두 모델의 학습 슬롯에 있어야 하고 검증일은 F 학습일 이후여야 합니다.
- 지점과 센터가 일치하고 운행 현황·작업 잔량·최근 이용량과 재고 기준이 준비된 곳에만 10분간 마일리지와 트럭 목표를 제공합니다. 권장량은 목표와 현재 재고의 차이로, 차량 배정 전 수량입니다. `rlAvailable=false`인 지점에는 정책을 적용하지 않습니다.
- [전체 계획 계산](../../src/ai_backend/api/full_plan.py)은 같은 요청·버전·결과에 같은 정책 ID와 센터별 계획 ID를 부여합니다. 등록하지 않은 지자체나 날짜는 미지원으로 반환합니다. 이 앱은 실시간 수요 수집이나 자동 배차를 수행하지 않습니다.

#### TRUCK_TARGETS 요청

같은 서울 앱과 URL을 사용합니다. [명세 예시](../../tests/fixtures/prediction_api_v1.json)의 `targets.request`에서 요청 형식을 확인할 수 있습니다. 예시의 날짜와 ID는 실제 실행 대상에 맞춰야 합니다.

1. Prediction에서 마지막 `FULL_PLAN`의 센터별 `planId`, `validFrom`, `validUntil`과 지점별 `stationId`, `minInventory`, `targetInventory`, `maxInventory`를 저장합니다. 초기 행동과 권장량은 빼고 이 기준만 센터의 `currentPlan`에 넣습니다.
2. 다음 10분 회차에 새 요청 ID·순번·시각, 최신 재고와 이용량, 센터 현황을 보냅니다. 현황이 없으면 `operationsAvailable=false`로 보내고 `currentPlan`은 유지합니다. 차량 0대는 수신된 값입니다.
3. 응답은 30·60분 누적 전망과 10분간의 마일리지, 기존 계획 ID별 최신 목표 전체를 제공합니다. 이전과 같은 목표와 `NONE`도 포함합니다. 예측만 가능한 지점은 센터 목표에서 빠집니다. 잔량 차감과 배차는 FieldOps에서 처리합니다.
4. 갱신 응답으로 저장한 재고 기준을 덮어쓰지 않습니다. 유효한 기준이 없거나 만료되면 `currentPlan` 없이 `FULL_PLAN`을 요청합니다. 예를 들어 08:10 복구 계획은 09:50에 갱신할 수 있고 10:00에는 새 계획이 필요합니다.

## FieldOps 연동 시험과 실패 처리

**[지역별 후속 시험](../experiments/plan.md#연동-최소-시험)** · 아래 서울 로컬 시험은 대전 F 또는 Java 공동 검증을 대신하지 않는다. 지역별 두 요청·장애·오접속·지급과 실제 작업을 대조하고 검증 전 지역 API를 자동 활성화하지 않는다.

FastAPI는 수요와 재고 기준, 지원하는 지점의 정책을 계산한다. [Prediction 대역](../../src/ai_backend/api/probe.py)은 응답을 검증한 뒤 메모리에 발행하고, [측정 도구](../../src/ai_backend/api/benchmark.py)는 Python FieldOps에 전달한다. 실제 메시지 발행, 마일리지 지급, 현장 배차는 발생하지 않는다.

### 관측 마감과 정책 적용

[⑭ 운영 검증](../models/reinforcement.md#기간과-관측-경계)에서 `baseTime`은 정책 적용 시각 T, 입력 마감은 T−2분이다. Prediction은 T−2분에 AI를 호출하고 유효한 결과를 T에 저장·발행한다. 지연 응답은 유효기간 안에서 저장한 시각부터만 적용한다. 아래는 현재 v1에서 검증할 수 있는 범위다.

- [입력 검증](../../src/ai_backend/api/prediction_input.py)은 KST 10분 경계와 `snapshotAt ≤ baseTime`을 확인하고 센터의 현황은 10분 미만인지 본다. [계약 테스트](../../tests/test_prediction_api.py)는 미래 스냅샷을 거절한다. 정확히 2분 전 관측, 누적 이용량의 종료 시각과 실제 수신 시각까지 보장하지 않는다.
- 08:30 회차에 08:28 기준 스냅샷·최근 실적을 요청한다. 08:29 사건은 환경에만 적용한다. 00시 적용분은 전일 23:58 관측과 전일 22:58부터의 실적이 필요하다. 현황 미수신과 0대는 분리한다.
- [계획 계산](../../src/ai_backend/api/full_plan.py)과 [응답 검사](../../src/ai_backend/api/prediction_output.py)는 전달 재고를 시작값으로 두고 T부터의 누적 수요를 적용한다. T−2분에 확보한 재고를 T의 근사값으로 쓰는 데 따른 오차는 별도로 검증한다. 두 시각 사이의 실제 거래를 미리 넣지 않는다.
- FO-12의 목표 **수신** 마감 후보 T+2분은 선행 **관측**과 별개다. 마감 후 도착한 목표로 그 회차를 다시 배차하지 않는다. 유효기간이 남으면 다음 계산부터 사용한다. 현행 `TenantModels`의 서울 F 경로와 별개로 두 지역의 운영 경로를 검증한다.

#### ⑪ 차등 지급 연동 계획

[행동 번호표](../models/reinforcement.md#행동-번호와-규칙-정책)와 [FO-22~24](../simulation/rebalancing.md#행동-연동-협의)에 따른 후속 검증이다. 현행 `_mileage`는 100P만 생성하는 `policy_points`를 이용한다. 응답 검사의 300P 상한만으로 200P 종단 전달이 확인되지는 않는다.

기존 E·F 검증용 절차다. 운영 후보 E0-A는 [v1 호환 조건](api.md#독립형-정책과-v1의-호환-조건)을 별도로 확인한다.

1. 서울 E·F와 대전 E의 지원 경로를 먼저 확인한다. 지급을 제공하는 회차에 방향별 지급 여부·금액 쌍 5개를 각각 주입한다. F에서는 같은 지급 번호의 세 트럭 선택이 같은 금액을 전달해야 한다. 외부 서비스에 내부 행동 번호를 단가로 전달하지 않는다.
2. 응답, Prediction 저장 결과, `EV-PRD-01`, Mileage 표시와 반납 후 적립을 지자체·대여소·순번·시각별로 대조한다. 보류·누락과 유효한 0P, 차량 0대와 현황 미수신을 구분한다. [P18·19](https://github.com/MoDuTa/ai-backend/blob/95a8ebaa1826fcb0ed7ca6f63505b0f404858310/docs/reinforcement/experiments.md#마일리지-정책과-원장-검증)의 지연·300P·개인 한도·예산 부족 사례를 재사용한다.
3. 차량 지시는 위임·NONE·목표 누락을 구별한다. 긴급 변경과 보호 후 결과는 작업 ID로 추적한다. 실제 백엔드 저장·발행·지급은 Python 대역과 별도 판정한다.

#### ⑫ 근무 경계 검증 계획

[FO-25~27](../simulation/rebalancing.md#근무-시작과-전체-계획)의 후속 연동 시험이다. 06시 기준이 유효할 때 07시 최신 목표로 배차를 시작하는 경우와 기준 만료로 복구 요청이 필요한 경우를 분리한다. 13시 추가 투입, 16시 교대와 22시 종료를 검사한다. 동일 센터·회차의 이벤트를 재전송해도 정책과 배차를 중복하지 않는다.

야간 정상 현황은 마일리지를 유지하며 신규 배차만 닫는다. 현황 미수신은 기존 보류 절차를 따른다. 차량 0대·전부 작업 중·근무 종료의 입력 표현과 [근무표 피처](../models/reinforcement.md#근무시간과-신규-배차-가능성)를 확인한 뒤 서비스 적용 여부를 판단한다. Python 모의 시험과 실제 이벤트 발행 결과는 분리한다.

### 검증 환경의 접근 범위

호출자 인증이 없는 로컬 검증 API다. 지자체 ID는 데이터 구분에 쓰인다. 공유 서버나 운영망에 공개하지 않는다. Docker Engine 28 이상과 Docker Compose를 사용한다. 구버전의 로컬 포트 공개 제약은 [Docker 포트 공개 안내](https://docs.docker.com/engine/network/port-publishing/)에서 확인한다.

- `average`와 `models` 이미지를 단독 실행하면 컨테이너 내부의 루프백 주소에서만 수신한다. 호스트에서 측정할 때는 [검증용 Compose](../../compose.api.yaml)를 사용한다.
- Compose는 전용 [브리지 네트워크](https://docs.docker.com/engine/network/drivers/bridge/)에서 컨테이너 간 통신을 끄고 호스트의 `127.0.0.1`에만 포트를 공개한다. 컨테이너 내부에서는 포트 전달을 위해 모든 인터페이스에서 수신한다. 다른 네트워크를 추가로 연결하거나 호스트 네트워크 모드를 사용하지 않는다.
- 같은 호스트의 로컬 프로세스는 공개 포트에 접근할 수 있다. 신뢰할 수 있는 검증 PC에서 필요한 입력만 읽기 전용으로 연결한다. 외부 서비스에 연결하려면 먼저 인증과 접근 권한 검사를 별도로 설계한다.

### 과거 평균 이미지로 재현하기

저장소 루트에서 Docker Desktop을 시작한다. 첫 번째 PowerShell에서 `$drive`를 서울 자료가 있는 `bike-ai`로 설정한다. 컨테이너에는 필요한 프로필만 복사해 읽기 전용으로 전달한다. 아래 예시는 기존에 없는 입력 폴더를 만든다.

```powershell
$inputs = Join-Path (Get-Location) 'data/api-average-input'
$profile = 'processed/bike/seoul/features/rental_profile/2025-07.parquet'
New-Item -ItemType Directory -Path (Split-Path (Join-Path $inputs $profile)) -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $drive $profile) -Destination (Join-Path $inputs $profile) -ErrorAction Stop
$env:MODUTA_API_INPUT = $inputs
$env:MODUTA_API_TARGET = 'average'
$env:MODUTA_API_DAY = '2025-07-02'
$env:MODUTA_API_TENANT = '001'
$env:MODUTA_API_PORT = '18222'
docker compose -f compose.api.yaml up --build -d prediction
docker compose -f compose.api.yaml port prediction 8000
docker compose -f compose.api.yaml logs prediction
```

포트가 `127.0.0.1:18222`로 표시되고 로그에 기동 완료가 기록된 뒤 진행한다. 두 번째 PowerShell에서도 `$drive`를 설정한다. 서울 API 벤치마크는 첫 자료 조회 전에 측정일을 사용 이력에 등록한다. 최종 시험에 개봉한 날짜는 측정할 수 없으며 측정 도중 실패해도 해당 날짜를 최종 시험에 사용할 수 없다. 측정에는 같은 날짜의 대여소 기준판·좌표·수용량, 정각 재고, 직전 60분의 10분 실적이 필요하다. 08시부터 10분 간격으로 26회 요청한다. 실제 10분을 기다리지 않는다. 출력은 새 파일만 허용한다.

```powershell
uv run --locked python -m ai_backend.api.benchmark --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --hour 8 --rounds 26 --port 18222 --output data/api22.json
```

첫 터미널에서 `docker compose -f compose.api.yaml down`으로 검증 컨테이너와 전용 네트워크를 정리한다. Docker 없이 [서울 앱](architecture.md#서울-full_plan-로컬-검증)을 직접 실행해도 같은 도구로 측정할 수 있다. 포트와 지자체, 날짜를 맞춘다. 호출 인증이 없어 공개 주소로 열지 않는다.

정책 F를 지정하면 API 시작 시 학습 체크포인트의 `predictor_version`과 실제 예측기를 대조한다. 모델 C는 학습에 사용한 모델 ID, 과거 평균은 알고리즘 판본이 일치해야 한다. 서울 로컬 API는 관측 선행 0분만 지원한다. 모델 C를 연결한 정책은 모든 학습일에 고정 예측(`DailyForecast`, `fixed-v1`)을 사용한 경우만 허용한다. 예측 방식이 따로 기록되지 않은 구판은 날짜별 예측기 클래스와 관측 마감으로 확인한다. 동적 예측(`dynamic-v1`)으로 학습한 정책 F는 모델 ID가 같아도 이 API에서 사용할 수 없다. 불일치하거나 확인할 수 없으면 시작을 중단한다. 검증 날짜별 피처와 프로필 체크섬은 응답용 판본에만 포함한다.

모델 C를 검증할 때는 위 컨테이너를 종료하고 같은 Compose 파일에서 빌드 대상을 바꾼다. `MODUTA_API_INPUT`은 서울 학습셋과 선택한 모델 폴더 `selected-model/`를 담은 검증용 루트로 지정한다. 학습셋은 `training_sets/` 또는 `regions/seoul/training_sets/` 아래에 `horizon-120m-v2/<피처 조합>/<기준월>/` 구조로 둔다. 두 경로가 모두 있으면 `training_sets/`를 우선한다. 아래 명령은 Compose의 기본 실행 인자를 덮어쓰므로 포트 전달과 실행 인자를 명시한다.

```powershell
$env:MODUTA_API_TARGET = 'models'
$env:MODUTA_API_INPUT = (Resolve-Path './data/api-model-input').Path
docker compose -f compose.api.yaml build prediction
docker compose -f compose.api.yaml run --rm --service-ports prediction --host 0.0.0.0 --drive-root /inputs --tenant-id 001 --day 2025-07-02 --model-c /inputs/selected-model
```

측정이 끝나면 Ctrl+C로 종료하고 위의 `down` 명령을 실행한다. F를 함께 검증할 때는 [앱 실행 인자](architecture.md#서울-full_plan-로컬-검증)를 확인한다. 기본 학습 라이브러리와 CPU용 강화학습 패키지, Docker 빌드 캐시와 가상 디스크까지 포함해 여유 공간을 먼저 확인한다. 지정한 모델과 해당 월 입력, 검증 매핑 등 필요한 자료만 컨테이너에 읽기 전용으로 연결하고 내부 경로를 사용한다. F 실행 기록은 컨테이너의 `/app/data/rebalancing_runs/` 아래에서 찾는다. 모델이 준비되지 않았을 때는 `average` 이미지만 사용한다.

### 결과 읽기

- `summary`는 전체 계획과 갱신을 나눠 기록한다. `publish_rate`는 전체 요청 중 모의 발행에 성공한 비율이다. HTTP 시간과 응답 바이트의 p50·p95·p100은 재시도 없이 성공한 요청에서, 총시간 분포는 실패를 포함한 모든 회차에서 구한다. p100은 최댓값이다.
- 유형별 요청이 없으면 `requests`는 0, `within_limits`는 `null`(미검증)이다. `combined_passed`는 FULL_PLAN과 TRUCK_TARGETS가 모두 통과한 경우만 참이다. 2회 이상 요청하면 한 센터의 계획 누락 등으로 갱신을 한 번도 실행하지 못한 경우에도 실패한다. `--rounds 1`은 최초 전체 계획만 점검하므로 `passed`가 참이어도 `combined_passed`는 거짓이다. 종료 코드는 `passed`를 따른다.
- 현행 모델 F의 API 요청에는 일 예산과 잔액이 없다. 기존 F 검증에서는 지자체 월 잔액과 개인 한도를 AI에 전달하지 않는다. 같은 공개 입력에서 잔액만 바꿔 AI 제안은 유지되고 Mileage 표시·승인 결과만 달라지는지 P20으로 검사한다. 기존 일 예산을 관측한 학습 결과는 별도 보고한다.
- `within_limits`가 참이려면 모든 회차가 첫 시도 30초 미만, 자료 조회 시작부터 모의 배차 완료까지 600초 미만이어야 한다. 매회 예측 가능 지점이 있고 센터별 배차 상태가 모두 `ok`여야 한다. 조건을 충족하지 못하면 보고서를 쓴 뒤 종료 코드 1을 반환한다. 이미지 기동과 최초 지점·센터 구성은 제외한다.
- `rounds`에서 예측·공동 정책 제공 지점 수, 시도별 상태, 수집·응답 검증·배차 시간, 센터별 방문 수·계획 거리(m)·배정·미배정량을 확인한다. `routing_over_budget`은 전체 100ms, 갱신 50ms의 센터별 탐색 예산을 부가 처리 포함 배차 시간이 넘은 횟수다. 10분 조건과 별도로 확인한다.
- 서울의 경도 기준 모의 센터 6곳에 회차마다 빈 트럭을 한 대씩 두고 잔여 작업은 0으로 시작한다. 정각이 아닌 회차에는 직전 정각 재고와 실제 관측 시각을 사용한다. 실제 차량 운영, 연속 경로, 시민 반응이나 정책 효과를 평가하는 실험은 아니다.

### 장애와 작업량 대조

**운영 추론과 로컬 Prediction 대역을 함께 검증합니다.** [입력 변환](../../src/ai_backend/inference/features.py)은 오류가 난 열만 지점별로 다시 검사합니다. 충돌한 대전 학습 ID는 양쪽 모두 제외하고 남은 공개 번호와 피처 행 순서를 맞춥니다. [E0-A](../../src/ai_backend/inference/mileage.py)는 최종 행동 점수에 유효하지 않은 값이 있으면 그 지점의 제안을 보류합니다. 공통 정규화나 모델 자체의 장애는 해당 정책 전체에 적용합니다. [응답별 처리 기준](api.md#5-오류와-재시도)을 참고하세요.

[Prediction 대역](../../src/ai_backend/api/probe.py)의 `submit`은 적용 2분 전부터 호출합니다. 미리 도착한 정상 응답은 대기하고, 적용 경계에 `publish_due(now)`를 호출하면 한 번만 반영합니다. 현장 대조 또는 다음 요청 전에도 대기 결과를 확인합니다. 늦게 도착한 유효 응답은 도착 시점부터 적용합니다. 갱신 요청은 전송과 발행 직전에 저장된 계획 ID·기간·지점별 범위를 다시 대조합니다. 만료되거나 더 최신 순번이 있으면 발행하지 않습니다.

운영 인증을 시험할 때는 호출 클라이언트에 지자체별 인증 헤더를 지정합니다. 호출 대역은 첫 전송 시 추적 번호가 없으면 생성하고 재시도에도 같은 번호와 본문을 사용합니다. [두 지역 HTTP 검사](../../tests/test_inference_mileage.py)는 합성 입력과 시험용 자격으로 응답 유실·500·503·잘못된 200을 재현합니다. 실제 Java Prediction의 영구 저장과 중복 방지, 여러 Pod의 판본 일치는 별도 통합 시험 대상입니다.

```powershell
uv run --locked --group rl pytest -q tests/test_inference_features.py tests/test_inference_mileage.py tests/test_inference_server.py
uv run --locked pytest -q tests/test_prediction_api.py tests/test_full_plan.py tests/test_prediction_probe.py tests/rebalancing/test_fieldops_contract.py tests/rebalancing/test_fieldops.py tests/rebalancing/test_vehicle_routing.py
```

- 타임아웃·전송 오류·500·503은 유효 회차 안에서 같은 본문으로 한 번만 재시도한다. 400·401·403·422와 응답 계약 위반은 재시도하지 않는다. 실패·만료·중복·역순 응답은 발행하지 않는다. 이 보호는 단일 프로세스와 지자체에만 적용된다.
- 현황 누락 또는 10분 이상 지연 시 해당 센터의 공동 정책을 보류한다. 정책 만료 후에는 유효한 재고 범위에서 3대 이상 벗어난 지점에 기존 규칙을 적용한다. 기준도 만료되면 다음 회차에 전체 계획을 요청한다. 긴급·진행 중 작업은 별도로 보호한다.
- 서울·대전의 현행 400% 긴급 수거 기준은 [작업 생성 규칙 대조](../simulation/rebalancing.md#작업-생성-규칙-대조)의 공통 입력으로 확인한다. [이전 FieldOps v2.4 입력](../../tests/fixtures/fieldops_v2_4.json)은 100% 기준의 과거 결과 재현용이다. `expected`의 필요량, 추가량, 유지량, 배정량, 미배정량을 구분한다. Java 팀은 같은 입력으로 수량과 제약부터 대조하고 복수 경로의 경우 거리와 노선 변경을 별도 비교한다.

## 분리 API 전환 작업

01. 공통 서버 실행기에서 `--mode v1`과 `--mode v2`로 기존 계약을 각각 실행한다. v2의 판본 로딩, 준비 검사와 요청 실행을 분리 API에서도 재사용하도록 분리했다. 두 기존 계약의 인증 방식은 유지한다.

02. 세 POST의 요청·응답과 독립 실행 경계를 정의했다. 예산은 입력하지 않고 센터·계획은 트럭 요청에만 받는다. 모델 연결 전에는 결과를 보류한다.

03. 준비 조회와 POST는 본문 파싱 전에 지자체별 내부 인증을 검사한다. 순번과 응답 캐시는 프로세스·지역·API별이며 트럭 두 회차 유형은 한 순번을 쓴다. 복제본 간 중복 발행 방지는 Prediction에서 처리한다.

04. 분리 계약은 대여소 재고 마감 정각을 허용하고 수신 시각은 추적에만 쓴다. 센터는 마감 전에 수신해야 한다. 요청의 현 센터가 우선하고 미등록·거치대 불일치 지점은 개별 보류한다. CSV의 stationNo가 원본 번호다.

05. /forecast는 매 10분 모델 C의 세 구간을 합산한다. lightgbm-live-120m-v2는 features.parquet의 회차별 정적 입력과 요청의 최근 실적을 결합한다. manifest의 neighbors는 방식 → 방향 → 원본 번호 → 이웃 번호 배열이다. 후보 활성화 전에 선택 열이 요구하는 방식과 방향, 연결 형식, 자기 연결 및 중복을 검사한다. 필수 연결표가 없거나 잘못되면 기존 묶음을 유지한다. 이웃이 없는 지점의 빈 배열은 허용한다. T4·N-D에는 usageHistory 여섯 칸이 필요하다. 최근 1·3·6칸 합계를 요청의 10·30·60분 대여·반납 실적과 각각 대조한다. 요청의 null은 대조에서 제외하고 0건은 비교한다. 불일치한 지점은 개별 보류하고 일반 이웃 및 N-D 실적 집계에서 제외하되 연결 수는 유지한다. 준비한 시각 외에는 지점 예측을 보류한다.

06. split-v2 묶음은 예산이 없는 E0-A 24열·정책 명세 7과 uncapped-training 기록을 검증한다. 통합 v2와 분리형은 같은 학습 모듈의 24열 입력을 사용한다. 26열 판본은 기존 v1 전용이다. 분리 호출은 원 제안만 반환하고 미산출 지점은 과거 평균 규칙 C로 대체한다. 승인·잔액 관리는 백엔드에서 수행한다.

07. 트럭 T는 서버에서 근무표를 조회한다. 서울은 seoul_supply의 계절별 센터 차량·조별 인원과 교대 중복 제거, 대전은 현 학습 설정 mock-1 모의 1대(24시간)를 쓴다. activeTruckCount는 관측값으로 구분한다. split-v2의 centerMap은 서비스 센터 ID → 학습 센터 ID이며 학습 센터 목록에 없는 센터의 지점만 규칙으로 위임한다. 같은 요청의 기존 센터는 T 개입률을 유지한다. truck은 RULE 또는 policy/truck 아래 T 57열 판본 참조다. FULL_PLAN은 운행 현황이 없어도 가능한 truckPlan을 별도로 반환한다.

08. split-v2 전용 로더는 지역별 활성 묶음과 직전 정상 묶음을 전환 후 10분 미만 유지한다. 이 프로세스에서 이전에 읽은 판본으로 복귀하면 직전 판본을 철회한다. 재시도 캐시에도 같은 제한을 적용한다. Pod 재시작 시 이전 판본 이력은 사라져 BUNDLE_MISMATCH가 가능하다. 결과 version은 개별 모델·규칙 버전이다.

09. Dockerfile.split의 production은 --mode split과 S3 또는 읽기 전용 로컬 묶음을 사용한다. demo는 실행 시 서울·대전 합성 CSV·LightGBM·E0-A·규칙 배차를 메모리에 만든다. 실제 모델 성능 검증과 분리하고 운영 로더에서는 synthetic 표식을 거절한다.

10. 서울·대전 병렬 요청, 장애 격리, 동일 요청 재시도, 계획 승계와 응답 재현을 [계약 테스트](../../tests/test_split_api.py)와 [합성 CPU 시험](../../tests/test_split_bundle.py)에서 확인한다. [OpenAPI](openapi-split.json)와 [응답 예시](examples-split.json)는 테스트에서 생성 앱과 대조한다.

### 분리 API의 모델 C 패키지

기존 두 LightGBM 판본은 수치 인코딩과 파일명을 유지한다. 새 `model-c-live-120m-v3`는 `split-v2` 전용이며 지역별로 LightGBM·XGBoost·CatBoost·Random Forest 중 하나를 사용한다. 타깃별 파일을 개별 구현으로 다시 읽을 때 발생하는 인코딩 차이를 줄이기 위해 [공통 복원기](../../src/ai_backend/inference/artifacts.py)와 학습 평가용 변환기를 사용한다. `COMPLETE`와 승인한 명세 해시, 120분 구간과 타깃 6개, 파일명·체크섬·열 순서와 시험 예측을 확인한다. Random Forest는 학습 실행 ID와 scikit-learn 판본이 맞는 skops 파일만 읽는다. 요청·응답 형식은 같다.

v3에서 `station_no`를 학습 피처로 쓰면 패키지 생성과 서버 로딩 시 각 행의 번호를 기준판과 같은 규칙으로 변환해 `sourceStationId`와 대조한다. 서울은 앞자리 0을 뺀 조회 키를 쓰고 대전은 `ST0003`처럼 0을 포함한 전체 번호를 쓴다. 학습 범주 변환에는 원본 `station_no`를 유지한다. 행 순서를 바꿔도 되지만 번호가 누락되거나 다른 대여소를 가리키면 후보 전체를 거절하고 기존 정상 모델을 유지한다. 해당 피처가 없는 모델은 번호 열을 요구하지 않는다.

학습 PC에서 다음과 같이 분리 API용 예측 후보를 만든다. `--split-features`를 생략하면 기존 v1 패키지를 만든다. 이 명령은 로컬 후보를 만들며 S3 게시와 활성화는 별도 승인 절차로 진행한다.

```powershell
uv run python -m ai_backend.inference.package --kind forecast --region seoul --version c01 --source <학습결과> --output-dir <후보폴더> --split-features <정적피처.parquet> --neighbors <이웃.json>
```

- 원본 Parquet의 파일 메타데이터는 `region`, 학습 명세와 같은 `run_id`, `local_only=false`를 갖는다. 배포용 `version`과 학습 실행 ID는 별개다. `sourceStationId`는 문자열, `predictionAt`은 KST 10분 경계, `availableAt`은 정책 적용 2분 전보다 이른 시각이다. 대여소와 회차 조합은 고유해야 한다.
- 식별·시각 열 외에는 학습에 사용한 정적 열의 **인코딩 전 값**만 넣는다. 예를 들어 `station_no`에는 학습 때 사용한 원본 문자열을 넣는다. 학습 사전으로 LightGBM·Random Forest의 코드를 복원하고 XGBoost는 저장된 범주형 자료형을 적용한다. CatBoost는 저장된 문자열 변환과 결측 토큰을 사용한다. 최근 실적·이웃 집계는 요청마다 다시 계산한다. T4·N-D는 추가로 `usageHistory`가 필요하며 이웃을 쓰지 않으면 `--neighbors`를 생략한다.
- 생성기는 [패키지 검사](../../src/ai_backend/inference/package.py)에서 같은 복원기로 첫 행과 모의 동적 값의 시험 추론을 수행한다. 합성 검증 범위는 [알고리즘별 회귀 시험](../../tests/test_split_forecast.py)에 있다. 실제 기간의 정적 행 생성과 승인 대상 대여소의 전 구간 확보율 검증은 별도다.

### PPO 체크포인트 호환성

두 지역의 E0-A 24열과 T 57열, 서울 전용 E0-A 28열은 각자 학습한 관측 순서·정규화 통계·행동 규칙으로 복원한다. E0-A와 T의 학습 실행 ID나 학습 단계가 같을 필요는 없다. 지역과 본 학습 판본, 적용 가능한 달력과 배차 조건을 각각 확인한다. 기존 E/F나 개발용·로컬 전용 체크포인트는 그대로 배포할 수 없다. 모델 채택과 공유 승인은 이 검사로 대체하지 않는다.

PyTorch가 텐서 자료형을 암묵적으로 바꾸면 로딩 자체는 성공해도 정책 점수가 달라질 수 있다. [운영 복원기](../../src/ai_backend/api/independent_artifacts.py)는 해시와 크기를 확인한 `policy.pt`에서 CPU로 가중치만 읽는다. 로컬과 운영이 같은 [복원 함수](../../src/ai_backend/rebalancing/policy_checkpoints.py)를 사용해 텐서를 복사하기 전에 이름·크기·자료형·저장 형식을 대조하고 [통계와 갱신 이력](../experiments/training-strategy.md)의 유효성을 검사한다. 운영에서는 평가 모드로 행동을 결정하며 재개용 옵티마이저와 난수 상태를 읽지 않는다. [합성 체크포인트 대조](../../tests/test_split_policy_compatibility.py)에서는 학습과 서버가 같은 재고에서 선택한 지급액·트럭 목표와 고갈 시 규칙 위임을 비교한다. 실제 채택 후보별 검산은 게시 전에 따로 수행한다.

### 배포 후보 조회

[배포 후보 목록](../../src/ai_backend/ui/deployment_models.py)의 `list_deployment_models(models_dir, drive, region=...)`는 지역별 후보와 읽기 오류를 별도로 반환한다. 같은 실행이라도 동기화 상태가 다를 수 있어 로컬과 Drive의 지도학습 사본을 경로별로 표시한다. 목록 수는 고유 모델 수와 다를 수 있다.

- 지도학습은 실행 제목·학습 월·검증 월·알고리즘·입력 열과 저장된 검증 지표를 제공한다. 지표는 구간별 대여·반납 정답별 점수의 평균이다. 재고 오차는 별도로 평가한다. 120분 모델 6개의 배포 규격을 검사하고 제외 사유를 남긴다.
- 로컬 정책은 실행별 최신 저장 단계를 기본으로 읽는다. 이전 단계는 `policy_candidate(region, run_id, steps)`로 지정한다. 최신 단계가 손상되면 오류를 보고한다. 본학습 E0-A·T의 관측과 행동 규격을 확인하고 T의 모든 행동이 강제된 경우 제외한다. 학습 손실과 보상은 학습 진단용이며 호환 정책도 배포 변환 승인이 필요하다.
- Drive에서 대용량 파일을 매번 읽지 않도록 목록에서는 명세와 파일 상태를 확인한다. 선택한 후보의 `verify_weights()`로 실제 파일과 기록된 SHA-256을 대조한다. 조회와 검사는 모델 채택이나 S3 게시를 수행하지 않는다.

### 학습 플랫폼의 로컬 배포 패키지

배포 후보를 다른 PC나 게시 단계에서 재검사할 수 있도록 [로컬 패키지 생성기](../../src/ai_backend/inference/deployment.py)가 준비된 파일을 지정한 출력 폴더 아래 `<지역>/<묶음 판본>/`에 복사한다. 구성 요소의 학습 ID, 구성 요소 배포 판본, 묶음 판본을 각각 유지한다. 묶음과 구성 요소 판본은 분리 API의 40자 제한을 따르며 완성된 로컬 판본 경로는 재사용하지 않는다.

- `files/` 하위 경로는 운영 로더가 사용하는 S3 키와 일치한다. 서울과 대전의 모델 폴더 및 지자체별 대여소 기준판 경로를 대조한다.
- `deployment.json`에는 스키마 판본, `split-v2` 계약, 지역, 지자체 번호, 묶음 판본, 파일별 S3 키·바이트 수·SHA-256을 기록한다. 패키지의 `COMPLETE`는 이 명세의 해시다. 준비 중 실패하면 최종 판본 폴더가 등장하지 않는다.
- 완료 표시는 명세와 복사본의 무결성 확인에 사용한다. 구성 요소 검증과 운영 승인은 각각 별도로 진행하고, `active.json`은 승인된 조합을 전환할 때 작성한다.

[학습 플랫폼 배포 작업](../../src/ai_backend/inference/split_package.py)은 모델 C와 E0-A를 묶고 트럭은 규칙 배차 또는 T 중 하나를 고른다. 정책 변환 시 원본 완료 해시를 대조한다. 관측·행동 정의·정규화·가중치와 복원에 필요한 학습 근거를 보존하고 재개 파일을 제외한다. 공유 검토 근거를 기록한 뒤 선택한 회차에 운영 로더로 복원한다. 같은 입력에서 확인한 E0-A 지급 결과를 저장하고 수요 예측·배차 평균·대여소 매핑 범위를 집계한다. `deployment.json`의 `release`에 운영 조합안을 담고 적용 승인은 게시 절차에서 진행한다.

서울 C0를 마일리지 상대로 학습한 T는 날짜별 `seoul_campaign` 근거를 패키지에 보존한다. 배포 후보 조회와 패키지 생성, 운영 로더는 지원하는 캠페인 판본, 학습일과 적용일의 일치, 출처, 0 이상의 정수 대상 수, SHA-256 형식의 명단 해시를 확인한다.

[S3 게시 도구](../../src/ai_backend/inference/s3_deployment.py)는 운영 경로의 파일에 SHA-256과 조건부 쓰기를 적용한다. 같은 내용은 재사용하고 파일 대조가 끝나면 `models/<지역>/deployments/<묶음 판본>/deployment.json`을 게시한다. 운영 전환에서 원격 파일과 최신 기준판으로 복원한 뒤 `models/<지역>/active.json`을 갱신한다. 직전 포인터는 `models/<지역>/releases/<묶음 판본>/active.json`에 보존한다. 첫 전환은 객체 없음 조건, 기존 포인터 교체는 조회한 ETag의 일치 조건을 사용한다. [S3 조건부 쓰기](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)

### 배포 묶음 점검

- `python -m ai_backend.inference.server --mode split`으로 실행한다. 기존 v1과 통합 v2는 각각 `--mode v1`, `--mode v2`다. [분리형 이미지](../../Dockerfile.split)는 `uv sync --locked --only-group inference-s3 --only-group rl`로 네 가지 회귀 알고리즘과 CPU PyTorch를 설치한다. 모델 파일 복원용 임시 디렉터리에 쓰기 권한이 필요하다. 읽기 전용 컨테이너에서는 `/tmp`에 모델 파일 크기를 고려한 임시 볼륨을 제공한다.
- `models/{region}/active.json`의 `format`은 `split-v2`다. 공통 참조 형식은 [Release](../../src/ai_backend/api/independent_artifacts.py)에 정의한다. 묶음·개별 버전은 최대 40자이고 승인된 파일은 같은 버전으로 덮어쓰지 않는다. CSV는 stationId·stationNo·centerId·capacity·latitude·longitude·changedAt이 필요하다. tenantId가 있으면 요청 지역과 대조한다.
- `centerMap`은 예를 들어 서울에서 `{"center-001":"이수"}`, 대전에서 `{"center-002":"mock-1"}`이다. 실제 매핑과 근무표는 배포 전에 해당 지역 담당자가 확인한다. 합성 대수를 실측 대수로 해석하지 않는다.
- T는 `models/{region}/policy/truck/{version}/manifest.json`과 `policy.pt`를 읽는다. 승인된 T의 `spec.mileage_partner`는 규칙 C 또는 실행 ID·양수 학습 단계·가중치 체크섬이 고정된 E0-A여야 한다. 학습 상대와 운영 시점의 마일리지 정책은 별도로 선택한다. T를 채택하지 않은 지역은 `truck: "RULE"`로 지정한다. 새 묶음에서 로드가 실패하면 이전 활성 판본을 유지한다. 운영 중 T의 개별 추론이 실패하면 규칙으로 전환한다.
- 운영용 S3, EKS, 실모델, 실제 Prediction 저장·발행 및 복구 시간은 합성 시험과 별도로 검증한다. 실제 운영 배포와 ECR 발행은 이 작업에 포함되지 않는다.


### 대전 독립형 배포 전 대조

**13·07-3-2**　`[설계결정]` 아래 항목은 신규 환경 모델의 연동 조건이다. 현행 split-v2의 합성 시험, 로컬 모의 채택, 실제 운영 승인을 따로 기록한다. 이 설계만으로 API 필드를 추가하거나 운영 정책을 활성화하지 않는다.

1. **K의 출처**　백엔드 협의상 대전 시험 CSV의 `capacity=10`은 실제 값 부재로 둔 개발·시험 기준 CAP-01이다. 대여소별 변경이 가능하다. [CAP 선정](../experiments/plan.md#대전-독립형-사전-실험과-채택) 후 적용할 지점별 K와 산정판·시점·대상 목록을 고정한다. 시민 반납 차단선으로 해석하지 않는다.
2. **배포 전 로컬 대조**　지역과 공개 번호로 학습 지점·서비스 ID·센터를 매핑하고 중복·미연결·운영 중지·학습 미포함·예측 미지원·K 누락 및 불일치를 분리한다. 시험용 ID나 센터를 운영 ID로 고정하지 않는다. `[실측]` 2026년 12월 팀이 공유한 시험판 `002.csv` 매핑 대조 결과에서 대전 시험 CSV 1,377곳 중 1,372곳이 연결됐고 `ST0430`과 `ST1557`~`ST1560` 다섯 곳은 `stationNo`가 비어 있었다. 이 수치는 해당 시험판의 대조 근거로만 남긴다. 지도학습 이력에 없는 지점을 강화학습 검증 전용 지점으로 분류하지 않는다. CSV 연결 성공만으로 예측 지원을 판정하지 않는다. 학습 K와 배포 예정 K가 다르면 영향 지점·비율·재고율과 목표·마스크 변화를 보고, 입력 호환 시 새 K로 고정 모델을 로컬 재평가한다. 미해결·비호환·기준 미달이면 전환을 보류하고 재학습 필요성을 검토한다.
3. **시간과 권한**　입력 기준 시각과 실제 수신 시각을 확인한다. 온라인 요청의 마감이 [00:58 관측과 01시 판단](../simulation/rebalancing.md#대전-독립형-운영일)을 재현하는지 검사한다. [분리 API의 수신 조건](prediction-v2.md#관측-마감과-적용-시각)에서 대여소 `receivedAt`은 추적용이고 센터는 마감 전에 수신해야 한다. API가 허용하는 이전 스냅샷과 모의 첫 관측의 정확한 마감을 구분한다. 최근 거래는 발생 시각과 입력 고정 시점까지의 수신 여부를 함께 대조한다. 서버에서 미래 사건을 복원하거나 요청마다 실험하지 않는다. `centerMap`과 외삼동 근무표·편성을 함께 확인한다. `activeTruckCount`와 근무표 대수는 별도다. 현재 모의 1대 설정으로 새 T를 제공하지 않는다. 지급 확정은 Mileage, 차량·수량·경로는 FieldOps가 담당한다.
4. **배포 단위**　로컬 학습·검증 후 승인한 추론 묶음만 버전별 S3 경로에 게시하는 방식을 전제로 한다. Docker 추론 서버가 지정 판본을 읽는다. 모델별 해시·열 순서·정규화·K와 센터 매핑·근무표·호환 환경·규칙 대체 조건을 묶음 명세와 대조한다. 서버에는 전체 학습 이력이나 재학습 장치가 필요하지 않다. 규칙 배차 선택 시 T를 강제하지 않는다.
5. **단독 T의 운영 자격**　규칙 C 지급과 학습 트럭 T를 정상 조합으로 선택·유지하고 장애 대체와 구분해 기록할 수 있어야 한다. [현재 분리 API](prediction-v2.md#관측-마감과-적용-시각)의 `MILEAGE_FALLBACK`은 이 자격을 충족하지 않는다. E0-A를 일부러 실패시켜 T를 서비스하지 않는다. 정상 C 선택과 운영 승인이 갖춰질 때까지 단독 T는 모의 진단과 결합안의 대조에만 쓴다. 이 설계로 API 필드나 기본 동작을 변경하지 않는다.
6. **전환과 철회**　동일 입력의 로컬·컨테이너 결과, 한 정책 장애 격리, 보류와 규칙 위임·명시적 0%, 재시도 중복 방지와 직전 승인 묶음 복구를 확인한다. 불일치를 임의의 10개·0대·0P로 덮지 않는다. 실제 지연 허용선, 운영 K·차량 자원, 백엔드 공동 시험과 담당자 승인은 전환 전에 별도로 확인한다.

**판본 대조** · [#159의 v1 JSON 응답 규칙](api.md#3-응답-적용)은 `forecastVersion`·`policyVersion`의 공개 표기에만 적용한다. 40자 이하와 `null`은 유지하고 더 긴 값은 35자 식별자로 보낸다. 배포 명세·체크포인트는 원본 판본과 서명으로 대조한다. split-v2 응답이나 학습 재개 검사에 이 단축 규칙을 적용하지 않는다.

#### 신규 대전 학습과 추론의 동등성 검사

`[구현·합성 검증]` 대전 v002는 구판 대전과 정책 열 수가 같아도 근무표·K·재고 충돌 처리·계절별 허용 행동이 다르다. [로컬 대조](../../src/ai_backend/inference/split_truck.py)의 `TashuComparison.from_spec`은 검증된 체크포인트에서 날짜표·T08 고정 분할·배차 주기와 일별 근무표를 대조한다. 같은 전체 지점의 센터·K·운영 여부가 학습 서명과 일치하고 반납 상한이 없는 후보망을 사용할 때 [분리 지급 계산](../../src/ai_backend/inference/split.py)과 트럭 계산에 이 설정을 명시한다. [복원 검사](../../tests/rebalancing/test_tashu_recovery.py)에서는 같은 08시 합성 상태의 관측·마스크·정규화·결정적 행동을 대조한다.

대전 구판 T의 `truck-dispatch-v1` 마스크는 매 회차 배차를 전제로 한다. 모든 학습일이 R1인 경우에만 복원한다. 서울과 대전 v002에는 이 예외를 적용하지 않는다.

기존 배포 명세는 신규 운영일의 지점별 K와 근무표·후보망을 한 묶음으로 보장하지 않는다. [운영 로더](../../src/ai_backend/api/independent_artifacts.py)는 대전 운영일 판본의 E0-A와 T를 현행 묶음으로 활성화하지 않는다. 대전 구판의 모의 1대와 거치대 반납 제한, 서울의 기존 주기 복원은 유지한다. 이 대조 경로를 요청 필드로 노출하지 않는다. [합성 연동 검사](../../tests/test_tashu_split.py)는 기준판 변경과 마감·대체·위임을 검사한다. 실제 승인 묶음과 컨테이너, Java FieldOps와의 공동 검산은 아래 조건에 따라 별도 진행한다.

| 대조 항목 | 현행 경로와 전환 조건 |
|---|---|
| T 배차 복원 | 현행 운영 로더는 서울 T에만 주기 복원을 적용한다. 신규 대전 로컬 대조는 `spec.dispatch`의 주기를 외삼동 편성과 결합한다. 신규 대전은 [T08·R1·고정 분할](../simulation/rebalancing.md#대전-트럭-근무와-개입)을 FieldOps 실행 조건과 배포 전에 대조한다. T는 개입률만 정하며 작업 분할을 지시하지 않는다. 복원 불가·불일치 시 해당 모델 전환을 보류한다. R4로 학습한 T를 매 10분 개입으로 바꾸지 않는다. |
| 차량·계획 | 57번째 열은 적용 시각의 편성이다. 마감 시점 `activeTruckCount`와 적재·여유가 학습의 업무 중 차량 집합과 같은 의미인지 백엔드와 대조한다. 확인된 0대 위임과 입력 누락을 구별한다. [중복 행동과 이전 계획의 불균형 표시](../models/reinforcement.md#t-관측과-허용-행동의-공통-기준)를 검사한다. K·충돌 처리와 배차 주기는 선정 판본과 맞춘다. 재사용한 `currentPlan`에는 최초 충돌 표시를 추정하지 않는다. 새 K가 충돌 판단을 바꾸면 [충돌 검산](../experiments/plan.md#대전-cap-예외와-재고-충돌-선정)부터 영향을 확인한다. |
| FieldOps 동등성 | 같은 차량·재고·잔량·시각으로 [Java T08 설정](https://github.com/MoDuTa/backend/blob/fddc64739a8dac174f39dddc0b6e8474abe87477/services/field-ops/src/main/java/com/moduta/fieldops/infra/solver/RouteSolverProperties.java#L9-L29)과 Python의 전체·부분 후보, 보호 방문, 배정·미배정량, 복귀와 수불을 대조한다. 프리셋 이름만으로 같은 동작을 보장하지 않는다. |
| 고장 적재와 센터 하차 | Java는 [기존 고장 적재의 중간 센터 하차](https://github.com/MoDuTa/backend/blob/fddc64739a8dac174f39dddc0b6e8474abe87477/services/field-ops/src/main/java/com/moduta/fieldops/infra/solver/OrToolsRouteSolver.java#L178-L225)를 기본 허용한다. 현재 AI 탐색에는 같은 선택 노드가 없다. 공동 검산에서만 해당 옵션을 끄고 먼저 대조한다. 고장 적재가 있는 사례는 운영 설정을 켜고 잔여 용량·노선·복귀 차이를 따로 확인한다. 이 대조를 위해 새 고장 발생 모형을 추가하지 않는다. 실제 노선 확정과 저장까지 확인한 뒤 운영 동등성을 판단한다. 중대한 차이는 전환을 보류하고 협의한다. |
| 정기·긴급 | 07시 근무 시작, 휴게, 자정 이후 야간조와 01시 종료, R5 정기 사이 긴급 사례를 확인한다. 비정기 위임이 일반 신규 배차를 열지 않도록 FieldOps와 함께 검증한다. |
| 지급·반납 | [E0-A와 규칙 대체](../../src/ai_backend/inference/split.py) 모두 같은 겨울 대여 제한을 적용한다. 구판 대전 후보망의 `RACKS`를 신규 환경에 계승하지 않는다. K를 초과한 정상 재고와 추가 반납, 마감 이후 거래의 차기 회차 반영을 확인한다. |
| 결과 해석 | 내부 보류·규칙 위임·모델 장애에 의한 대체·명시적 0을 추적한다. 대체 성공으로 학습 정책 적용률을 올리지 않는다. 기존 응답으로 구분할 수 없는 사유는 내부 기록에 보존하고 외부 계약 변경은 별도 협의한다. |

### 분리 API 로컬 검증 기록

- [지역별 모델 조합 시험](../../tests/test_split_integration.py)은 두 지역이 서로 다른 알고리즘을 선택한 상태에서 세 API의 개별 판본과 서울 후보의 손상 시 정상 묶음 유지 여부를 검사한다. `uv run --locked --group rl pytest tests/test_split_integration.py tests/test_split_forecast.py tests/test_split_policy_compatibility.py`로 관련 합성 시험을 실행한다.

- 서울·대전 분리 API 전용 테스트 25건이 통과했다. 합성 CPU 시험에는 모델 C, 24열 E0-A와 독립 T를 포함했다.
- Docker의 demo와 production 이미지를 모두 빌드했다. demo에서 두 지역의 수요·마일리지·트럭 요청 총 6건은 모두 HTTP 200으로 유효한 결과를 반환했다. 이때 트럭은 규칙 배차였다. production에서 모델 경로가 비어 있으면 두 지역 모두 준비 상태가 503이었다.
- Windows에서 전체 테스트 3,448건 중 3,392건 통과, 52건 실패, 4건 건너뜀을 기록했다. 실패한 52건은 학습·튜닝 관련 테스트였다. PC 공용 작업 잠금 충돌, 화면 상태 대기 실패, 263자 경로의 평가 파일 확인 실패가 있었다.
- 실패한 52건은 짧은 임시 경로와 테스트 프로세스 전용 `LOCALAPPDATA`를 지정하고 `pytest --lf --lfnf none`으로 다시 실행해 모두 통과했다. 테스트 코드와 대기 제한은 그대로 유지했다. 전체 실행과 재실행의 조건이 다르므로 개별 실패의 원인을 단정하지 않는다.
