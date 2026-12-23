# 서울 추론 API와 FieldOps 로컬 검증

FastAPI는 수요와 재고 기준, 지원하는 지점의 정책을 계산한다. [Prediction 대역](../../src/ai_backend/api/probe.py)은 응답을 검증한 뒤 메모리에 발행하고, [측정 도구](../../src/ai_backend/api/benchmark.py)는 Python FieldOps에 전달한다. 실제 메시지 발행, 마일리지 지급, 현장 배차는 발생하지 않는다.

## 관측 마감과 정책 적용

[⑭ 운영 검증](../reinforcement/design.md#기간과-관측-경계)에서 `baseTime`은 정책 적용 시각 T, 입력 마감은 T−2분이다. 이 기준은 연동 목표다. 아래는 `6d904ab6`에서 확인한 차이다.

- [입력 검증](../../src/ai_backend/api/prediction_input.py)은 KST 10분 경계와 `snapshotAt ≤ baseTime`을 확인하고 센터의 현황은 10분 미만인지 본다. [계약 테스트](../../tests/test_prediction_api.py)는 미래 스냅샷을 거절한다. 정확히 2분 전 관측, 누적 이용량의 종료 시각과 실제 수신 시각까지 보장하지 않는다.
- 08:30 회차에 08:28 기준 스냅샷·최근 실적을 요청한다. 08:29 사건은 환경에만 적용한다. 00시 요청은 전일 23:58 관측과 전일 22:58부터의 실적이 필요하다. 현황 미수신과 0대는 분리한다.
- [계획 계산](../../src/ai_backend/api/full_plan.py)과 [응답 검사](../../src/ai_backend/api/prediction_output.py)는 전달 재고와 구간 수요를 연결한다. T−2분 재고를 T의 재고로 간주할지, 별도 추정할지와 예측 구간 기준을 Prediction과 합의한다. 관측 뒤 2분의 실제 거래를 입력에 넣거나 구간 수요와 중복하지 않는다.
- FO-12의 목표 **수신** 마감 후보 T+2분은 선행 **관측**과 별개다. 양 요청에서 마감·결측·지연 사례를 검증하고 호출 수·재시도·전송량은 실측한다. 현행 `TenantModels`는 서울 외 공동 정책을 거부하므로 대전 F에는 지역별 연결과 계약 검증이 필요하다.

### ⑪ 차등 지급 연동 계획

[행동 번호표](../reinforcement/action.md#행동-번호와-규칙-정책)와 [FO-22~24](../reinforcement/fieldops.md#행동-연동-협의)에 따른 후속 검증이다. 현행 `_mileage`는 100P만 생성하는 `policy_points`를 이용한다. 응답 검사의 300P 상한만으로 200P 종단 전달이 확인되지는 않는다.

1. 서울 E·F와 대전 E의 지원 경로를 먼저 확인한다. 지급을 제공하는 회차에 방향별 지급 여부·금액 쌍 5개를 각각 주입한다. F에서는 같은 지급 번호의 세 트럭 선택이 같은 금액을 전달해야 한다. 외부 서비스에 내부 행동 번호를 단가로 전달하지 않는다.
2. 응답, Prediction 저장 결과, `EV-PRD-01`, Mileage 표시와 반납 후 적립을 지자체·대여소·순번·시각별로 대조한다. 보류·누락과 유효한 0P, 차량 0대와 현황 미수신을 구분한다. [P18·19](../reinforcement/experiments.md#마일리지-정책과-원장-검증)의 지연·300P·개인 한도·예산 부족 사례를 재사용한다.
3. 차량 지시는 위임·NONE·목표 누락을 구별한다. 긴급 변경과 보호 후 결과는 작업 ID로 추적한다. 실제 백엔드 저장·발행·지급은 Python 대역과 별도 판정한다.

### ⑫ 근무 경계 검증 계획

[FO-25~27](../reinforcement/fieldops.md#근무-시작과-전체-계획)의 후속 연동 시험이다. 06시 기준이 유효할 때 07시 최신 목표로 배차를 시작하는 경우와 기준 만료로 복구 요청이 필요한 경우를 분리한다. 13시 추가 투입, 16시 교대와 22시 종료를 검사한다. 동일 센터·회차의 이벤트를 재전송해도 정책과 배차를 중복하지 않는다.

야간 정상 현황은 마일리지를 유지하며 신규 배차만 닫는다. 현황 미수신은 기존 보류 절차를 따른다. 차량 0대·전부 작업 중·근무 종료의 입력 표현과 [근무표 피처](../reinforcement/state.md#근무시간과-신규-배차-가능성)를 확인한 뒤 서비스 적용 여부를 판단한다. Python 모의 시험과 실제 이벤트 발행 결과는 분리한다.

## 검증 환경의 접근 범위

호출자 인증이 없는 로컬 검증 API다. 지자체 ID는 데이터 구분에 쓰인다. 공유 서버나 운영망에 공개하지 않는다. Docker Engine 28 이상과 Docker Compose를 사용한다. 구버전의 로컬 포트 공개 제약은 [Docker 포트 공개 안내](https://docs.docker.com/engine/network/port-publishing/)에서 확인한다.

- `average`와 `models` 이미지를 단독 실행하면 컨테이너 내부의 루프백 주소에서만 수신한다. 호스트에서 측정할 때는 [검증용 Compose](../../compose.api.yaml)를 사용한다.
- Compose는 전용 [브리지 네트워크](https://docs.docker.com/engine/network/drivers/bridge/)에서 컨테이너 간 통신을 끄고 호스트의 `127.0.0.1`에만 포트를 공개한다. 컨테이너 내부에서는 포트 전달을 위해 모든 인터페이스에서 수신한다. 다른 네트워크를 추가로 연결하거나 호스트 네트워크 모드를 사용하지 않는다.
- 같은 호스트의 로컬 프로세스는 공개 포트에 접근할 수 있다. 신뢰할 수 있는 검증 PC에서 필요한 입력만 읽기 전용으로 연결한다. 외부 서비스에 연결하려면 먼저 인증과 접근 권한 검사를 별도로 설계한다.

## 과거 평균 이미지로 재현하기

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

첫 터미널에서 `docker compose -f compose.api.yaml down`으로 검증 컨테이너와 전용 네트워크를 정리한다. Docker 없이 [서울 앱](../deployment.md#서울-full_plan-로컬-검증)을 직접 실행해도 같은 도구로 측정할 수 있다. 포트와 지자체, 날짜를 맞춘다. 호출 인증이 없어 공개 주소로 열지 않는다.

정책 F를 지정하면 API 시작 시 학습 체크포인트의 `predictor_version`과 실제 예측기를 대조한다. 모델 C는 학습에 사용한 모델 ID, 과거 평균은 알고리즘 판본이 일치해야 한다. 불일치하거나 기록이 없으면 시작을 중단한다. 검증 날짜별 피처와 프로필 체크섬은 응답용 판본에만 포함한다.

모델 C를 검증할 때는 위 컨테이너를 종료하고 같은 Compose 파일에서 빌드 대상을 바꾼다. `MODUTA_API_INPUT`은 서울 학습셋과 선택한 모델 폴더 `selected-model/`를 담은 검증용 루트로 지정한다. 학습셋은 `training_sets/` 또는 `regions/seoul/training_sets/` 아래에 `horizon-120m-v2/<피처 조합>/<기준월>/` 구조로 둔다. 두 경로가 모두 있으면 `training_sets/`를 우선한다. 아래 명령은 Compose의 기본 실행 인자를 덮어쓰므로 포트 전달과 실행 인자를 명시한다.

```powershell
$env:MODUTA_API_TARGET = 'models'
$env:MODUTA_API_INPUT = (Resolve-Path './data/api-model-input').Path
docker compose -f compose.api.yaml build prediction
docker compose -f compose.api.yaml run --rm --service-ports prediction --host 0.0.0.0 --drive-root /inputs --tenant-id 001 --day 2025-07-02 --model-c /inputs/selected-model
```

측정이 끝나면 Ctrl+C로 종료하고 위의 `down` 명령을 실행한다. F를 함께 검증할 때는 [앱 실행 인자](../deployment.md#서울-full_plan-로컬-검증)를 확인한다. 기본 학습 라이브러리와 CPU용 강화학습 패키지, Docker 빌드 캐시와 가상 디스크까지 포함해 여유 공간을 먼저 확인한다. 지정한 모델과 해당 월 입력, 검증 매핑 등 필요한 자료만 컨테이너에 읽기 전용으로 연결하고 내부 경로를 사용한다. F 실행 기록은 컨테이너의 `/app/data/rebalancing_runs/` 아래에서 찾는다. 모델이 준비되지 않았을 때는 `average` 이미지만 사용한다.

## 결과 읽기

- `summary`는 전체 계획과 갱신을 나눠 기록한다. `publish_rate`는 전체 요청 중 모의 발행에 성공한 비율이다. HTTP 시간과 응답 바이트의 p50·p95·p100은 재시도 없이 성공한 요청에서, 총시간 분포는 실패를 포함한 모든 회차에서 구한다. p100은 최댓값이다.
- 유형별 요청이 없으면 `requests`는 0, `within_limits`는 `null`(미검증)이다. `combined_passed`는 FULL_PLAN과 TRUCK_TARGETS가 모두 통과한 경우만 참이다. 2회 이상 요청하면 한 센터의 계획 누락 등으로 갱신을 한 번도 실행하지 못한 경우에도 실패한다. `--rounds 1`은 최초 전체 계획만 점검하므로 `passed`가 참이어도 `combined_passed`는 거짓이다. 종료 코드는 `passed`를 따른다.
- 현행 모델 F의 API 요청에는 일 예산과 잔액이 없다. ⑧·⑪ 설계에서도 지자체 월 잔액과 개인 한도는 AI에 전달하지 않는다. 같은 공개 입력에서 잔액만 바꿔 AI 제안은 유지되고 Mileage 표시·승인 결과만 달라지는지 P20으로 검사한다. 기존 일 예산을 관측한 학습 결과는 별도 보고한다.
- `within_limits`가 참이려면 모든 회차가 첫 시도 30초 미만, 자료 조회 시작부터 모의 배차 완료까지 600초 미만이어야 한다. 매회 예측 가능 지점이 있고 센터별 배차 상태가 모두 `ok`여야 한다. 조건을 충족하지 못하면 보고서를 쓴 뒤 종료 코드 1을 반환한다. 이미지 기동과 최초 지점·센터 구성은 제외한다.
- `rounds`에서 예측·공동 정책 제공 지점 수, 시도별 상태, 수집·응답 검증·배차 시간, 센터별 방문 수·계획 거리(m)·배정·미배정량을 확인한다. `routing_over_budget`은 전체 100ms, 갱신 50ms의 센터별 탐색 예산을 부가 처리 포함 배차 시간이 넘은 횟수다. 10분 조건과 별도로 확인한다.
- 서울의 경도 기준 모의 센터 6곳에 회차마다 빈 트럭을 한 대씩 두고 잔여 작업은 0으로 시작한다. 정각이 아닌 회차에는 직전 정각 재고와 실제 관측 시각을 사용한다. 실제 차량 운영, 연속 경로, 시민 반응이나 정책 효과를 평가하는 실험은 아니다.

## 장애와 작업량 대조

```powershell
uv run --locked pytest -q tests/test_prediction_api.py tests/test_full_plan.py tests/test_prediction_probe.py tests/rebalancing/test_fieldops_contract.py tests/rebalancing/test_fieldops.py tests/rebalancing/test_vehicle_routing.py
```

- 타임아웃·전송 오류·500·503은 유효 회차 안에서 같은 본문으로 한 번만 재시도한다. 400·422와 응답 계약 위반은 재시도하지 않는다. 실패·만료·중복·역순 응답은 발행하지 않는다. 이 보호는 단일 프로세스와 지자체에만 적용된다.
- 현황 누락 또는 10분 이상 지연 시 해당 센터의 공동 정책을 보류한다. 정책 만료 후에는 유효한 재고 범위에서 3대 이상 벗어난 지점에 기존 규칙을 적용한다. 기준도 만료되면 다음 회차에 전체 계획을 요청한다. 긴급·진행 중 작업은 별도로 보호한다.
- [FieldOps v2.4 공통 입력](../../tests/fixtures/fieldops_v2_4.json)의 각 사례를 독립 실행한다. 목표 미수신과 `NONE`, 수거 잔량, 착수 후 보호, 빈 차량과 적재 한도, 긴급 작업과 부분 조정을 비교한다. `expected`의 필요량, 추가량, 유지량, 배정량, 미배정량을 구분한다. Java 팀은 같은 입력으로 수량과 제약부터 대조하고 복수 경로의 경우 거리와 노선 변경을 별도 비교한다.
