# 원격 학습 서버와 추론 API

[저장소 소개](../README.md) · [실행 명령](cli.md)

원격 학습 서버는 [PC Worker](storage.md#pc-worker-실행)에 학습을 요청합니다. [추론 API](#지자체-통합-api-계약)는 지자체별 예측 요청을 처리합니다. 두 서버의 실행 명령과 설정은 서로 다릅니다.

[API 컨테이너](../Dockerfile.api) · [API 검증 절차](rebalancing/api-check.md) · [CI](../ci/README.md)

## 학습 요청 서버

기존 로컬 대시보드와 별도로 [원격 요청 화면](http://127.0.0.1:8081)을 실행합니다. 서버는 Drive API로 서울 학습셋과 작업 상태를 조회하고 요청을 저장합니다. 로컬 학습기와 MLflow·Prefect를 로드하지 않습니다. **원격 웹**에서만 Google 로그인을 적용합니다.

1. 서버의 Drive 접근용으로 위의 `login --jobs`를 완료하거나 서버 전용 인증 정보를 설정합니다. 웹 로그인도 `MODUTA_GOOGLE_CLIENT_FILE`의 웹 클라이언트를 사용하며, 접속자에게는 `openid email`만 요청합니다.
2. `.env`에 `ALLOWED_EMAILS=member1@gmail.com,member2@example.org`처럼 Google 계정 이메일을 등록합니다. 빈 목록이나 잘못된 형식은 시작을 차단합니다. 변경 후 서버를 재시작합니다. Google OAuth 앱이 테스트 중이면 해당 계정도 Google의 테스트 사용자 목록에 등록합니다.
3. Google Cloud의 웹 클라이언트에 **접속 주소 + `/auth/google/callback`** 을 승인된 리디렉션 URI로 추가합니다. 기본 주소는 `http://127.0.0.1:8081/auth/google/callback`입니다. 기존 Drive 인증 주소를 쓰려면 `PORT=8080`으로 설정하고 로컬 대시보드와 Drive 로그인 명령이 8080을 사용하지 않을 때 실행합니다. 포트를 바꾸면 Google에 등록한 주소도 일치해야 합니다.
4. 실행 대상 PC의 ID를 `MODUTA_WORKER_IDS=desktop,laptop`처럼 등록하고 [Drive 작업 요청과 진행 상태](storage.md#drive-작업-요청과-진행-상태)의 `init`으로 각 PC 폴더를 준비합니다. 설정된 목록은 접속 상태를 나타내지 않습니다. 비워 두면 학습셋만 조회할 수 있습니다. 허용 계정은 등록된 모든 PC의 요청과 이력을 공유합니다. 로그인한 이메일이 `operator_id`로 Drive 요청 및 학습 기록에 남습니다.
5. 아래 명령을 프로젝트 루트에서 실행하고 Google 계정으로 로그인합니다. 로그인 세션은 한 웹 프로세스의 메모리에 8시간 유지됩니다. 상단 로그아웃 또는 재시작 시 무효화됩니다. 이미 등록된 학습 요청은 계속 처리됩니다.

Render에서는 로컬 `.env`가 자동 반영되지 않습니다. 서비스의 환경변수에 `ALLOWED_EMAILS`, `MODUTA_WORKER_IDS`, Drive 설정 및 `MODUTA_WEB_ORIGIN=https://서비스명.onrender.com`을 지정하고 Google에도 해당 HTTPS 콜백을 등록합니다. 이때만 서버가 외부 인터페이스에서 수신합니다. TLS는 프록시에서 종료하며, 웹 프로세스는 한 개로 운영합니다. `PORT`는 Render에서 할당합니다.

외부 이메일로 만든 Google 계정도 검증된 이메일이 목록에 일치하면 허용됩니다. [Google 안내](https://developers.google.com/identity/gsi/web/guides/verify-google-id-token)에 따라 Gmail·Google Workspace 외의 주소는 현재 소유자를 별도로 확인하고, 계정이 변경되면 허용 목록에서 삭제하세요.

```powershell
uv run --locked --env-file .env python -m ai_backend.ui.remote_dashboard
```

학습 라이브러리 없이 실행할 때는 별도 PowerShell 터미널에서 웹 전용 환경을 사용합니다.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-web'
$env:PYTHONPATH = 'src'
uv run --locked --only-group web --env-file .env python -m ai_backend.ui.remote_dashboard
```

- 피처 조합과 학습 월, 그 이후의 연속된 검증 월, 알고리즘을 선택합니다. 현재는 알고리즘 기본 설정을 사용합니다. 서버는 `training_sets/features-*/YYYY-MM/`에서 `manifest.json`, `features.parquet`, `targets.parquet`이 각각 하나씩 있고 비어 있지 않은지 확인합니다. 파일 내용과 체크섬 검증은 실제 학습 단계에서 필요합니다.
- **학습 요청 등록**은 지정한 PC의 대기열에 요청 한 건을 저장합니다. 전송 도중 응답이 끊기면 같은 화면에서 **같은 요청 다시 확인**을 눌러 동일 ID로 재시도합니다. 창을 닫았으면 이력부터 확인합니다. **이력 새로고침**으로 요청별 상태, 진행률, 최종 갱신 시각과 모델 ID를 볼 수 있습니다.
- 기존 로컬 대시보드의 **학습 시작**은 이 대기열을 거치지 않고 해당 PC에서 바로 실행됩니다.

## 지자체 통합 API 계약

Prediction이 10분마다 `POST /api/v1/tenants/{tenantId}/predict`에 한 지자체의 관측 자료를 보냅니다. AI 추론 API v1.0 검토안과 FieldOps v2.4를 기준으로 합니다. 기본 앱 `ai_backend.api.main:app`은 계약 확인용입니다. 모델을 지정하지 않은 이 앱은 유효한 요청에는 관측 지점별로 `predictionAvailable=false`, `rlAvailable=false`, `predictions=null`, `mileage=null`과 빈 센터 목록을 반환합니다. 테스트 예측값을 실제 응답에 넣지 않습니다.

```powershell
uv run --locked uvicorn ai_backend.api.main:app --host 127.0.0.1 --port 8000
```

[로컬 API 문서](http://127.0.0.1:8000/docs)에서 스키마를 조회합니다. 다른 PowerShell 창에서 다음과 같이 [명세 예시](../tests/fixtures/prediction_api_v1.json)의 전체 계획 요청을 보낼 수 있습니다.

```powershell
$examples = Get-Content -Raw -Encoding UTF8 tests/fixtures/prediction_api_v1.json | ConvertFrom-Json
$body = $examples.full.request | ConvertTo-Json -Depth 12
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/v1/tenants/001/predict' -ContentType 'application/json' -Body $body
```

- `FULL_PLAN`은 이전 기준을 생략합니다. `TRUCK_TARGETS`는 운행 현황 미수신 센터에도 유효한 `currentPlan`을 요구합니다. 운행 현황과 현재 재고가 실제 0인 경우를 구분합니다.
- [요청 모델](../src/ai_backend/api/prediction_input.py)의 `snapshot()`이 관측 지점을 ID 순으로 정렬해 엔진에 넘깁니다. [응답 검사](../src/ai_backend/api/prediction_output.py)는 지점별 소속, 누락·중복, 예측 재고 산식과 행동·금액·유효 기간을 대조한 뒤 요청 순서로 돌려줍니다.
- 추론 구현은 `create_app(predict)`에 주입합니다. 함수는 요청 객체를 받아 명세의 JSON 키를 사용하는 사전을 반환합니다. 미지원과 유효한 미지급·`NONE`은 별개입니다. 일시적 장애는 `ServiceUnavailable`로 알립니다. 검증 오류는 400 또는 422, 추론 실패는 500, 일시적 장애는 503입니다.
- [Docker 실행과 장애·배차 검증](rebalancing/api-check.md)에서 서울 전역 요청을 재현할 수 있습니다. 로컬 Prediction 대역이 동일 요청을 한 번 재시도하고 실패·중복 회차를 걸러냅니다. 실제 서비스의 인증·영구 저장·발행과 Java 배차는 별도 통합 검증이 필요합니다.
- 센터의 운행 현황이 없거나 기준 시각보다 10분 이상 오래되면 해당 센터의 마일리지와 트럭 목표를 함께 보류합니다. 가능한 수요 예측과 재고 기준은 계속 반환합니다.

### 서울 FULL_PLAN 로컬 검증

[서울 앱](../src/ai_backend/api/seoul.py)을 사용하려면 기본 앱을 종료하고 아래 두 방식 중 하나로 실행합니다. `$drive`는 공유 `bike-ai` 경로입니다. 시작할 때 지정일의 예측 자료를 고정하고, 요청을 받으면 해당 시각의 수요와 요청의 현재 재고로 전망과 기준을 계산합니다. 예측기를 바꾸거나 다른 날짜를 검증하려면 앱을 다시 시작합니다.

**과거 평균으로 시작**할 때는 해당 월의 `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet`만 있으면 됩니다. 지도학습 모델과 월별 학습셋 없이도 전체 계획과 목표 갱신 요청을 처리할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor average
```

[과거 평균 보완 방식](rebalancing/README.md#예측기-선택)은 같은 대여소·10분 칸에서 같은 요일, 평일 또는 주말, 전체 요일 순으로 근거를 찾습니다. 결과의 `forecastVersion`은 `past-avg-v2/적용일/프로필해시`입니다. 전망을 제공한 지점이 없으면 버전은 null입니다.

**모델 C로 시작**할 때는 120분 모델 폴더와 해당 월의 입력이 필요합니다. `--drive-root`에는 공유 루트를 지정하세요. 서울 학습셋은 `training_sets/`와 `regions/seoul/training_sets/`를 지원하며 두 폴더가 모두 있으면 `training_sets/`를 우선합니다. 하루 144회분의 수요를 미리 계산합니다. 기존처럼 `--model-c`만 지정해도 됩니다. 모델 로딩에 실패하면 시작을 중지합니다.

```powershell
$model = Join-Path $drive 'models/horizon-120m-v2/lightgbm/run-20261218-135932-cfbfb477'
uv run --locked --group rl python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor model-c --model-c "$model"
```

- 위 주소로 같은 지자체·날짜의 `FULL_PLAN`을 보냅니다. 30·60·120분 값은 기준 시각부터 누적한 대여·반납과 예상 재고입니다. 적정 범위를 산출할 수 있는 지점만 센터 계획에 넣습니다. 08:10에 복구하면 전망은 10:10까지, 재고 기준은 10:00까지 유효합니다.
- 두 예측기 모두 공동 정책을 검증할 때는 `uv run --locked --group rl python`으로 실행하고 명령 끝에 `--policy-f <로컬 F 실행 ID> --validated-centers "data/validated_centers.json"`을 추가합니다. 이때는 대여소 기준판과 수용량 자료도 필요합니다. 매핑 파일은 검증한 대여소 ID와 센터 ID의 문자열 사전입니다. 예를 들어 `{"101":"C01"}`처럼 작성합니다. 두 ID 모두 모델의 학습 슬롯에 있어야 하고 검증일은 F 학습일 이후여야 합니다.
- 지점과 센터가 일치하고 운행 현황·작업 잔량·최근 이용량과 재고 기준이 준비된 곳에만 10분간 마일리지와 트럭 목표를 제공합니다. 권장량은 목표와 현재 재고의 차이로, 차량 배정 전 수량입니다. `rlAvailable=false`인 지점에는 정책을 적용하지 않습니다.
- [전체 계획 계산](../src/ai_backend/api/full_plan.py)은 같은 요청·버전·결과에 같은 정책 ID와 센터별 계획 ID를 부여합니다. 등록하지 않은 지자체나 날짜는 미지원으로 반환합니다. 이 앱은 실시간 수요 수집이나 자동 배차를 수행하지 않습니다.

### TRUCK_TARGETS 요청

같은 서울 앱과 URL을 사용합니다. [명세 예시](../tests/fixtures/prediction_api_v1.json)의 `targets.request`에서 요청 형식을 확인할 수 있습니다. 예시의 날짜와 ID는 실제 실행 대상에 맞춰야 합니다.

1. Prediction에서 마지막 `FULL_PLAN`의 센터별 `planId`, `validFrom`, `validUntil`과 지점별 `stationId`, `minInventory`, `targetInventory`, `maxInventory`를 저장합니다. 초기 행동과 권장량은 빼고 이 기준만 센터의 `currentPlan`에 넣습니다.
2. 다음 10분 회차에 새 요청 ID·순번·시각, 최신 재고와 이용량, 센터 현황을 보냅니다. 현황이 없으면 `operationsAvailable=false`로 보내고 `currentPlan`은 유지합니다. 차량 0대는 수신된 값입니다.
3. 응답은 30·60분 누적 전망과 10분간의 마일리지, 기존 계획 ID별 최신 목표 전체를 제공합니다. 이전과 같은 목표와 `NONE`도 포함합니다. 예측만 가능한 지점은 센터 목표에서 빠집니다. 잔량 차감과 배차는 FieldOps에서 처리합니다.
4. 갱신 응답으로 저장한 재고 기준을 덮어쓰지 않습니다. 유효한 기준이 없거나 만료되면 `currentPlan` 없이 `FULL_PLAN`을 요청합니다. 예를 들어 08:10 복구 계획은 09:50에 갱신할 수 있고 10:00에는 새 계획이 필요합니다.
