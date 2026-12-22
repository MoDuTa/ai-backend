# 서울 추론 API와 FieldOps 로컬 검증

FastAPI는 수요와 재고 기준, 지원하는 지점의 정책을 계산한다. [Prediction 대역](../../src/ai_backend/api/probe.py)은 응답을 검증한 뒤 메모리에 발행하고, [측정 도구](../../src/ai_backend/api/benchmark.py)는 Python FieldOps에 전달한다. 실제 메시지 발행, 마일리지 지급, 현장 배차는 발생하지 않는다.

## 과거 평균 이미지로 재현하기

저장소 루트에서 Docker Desktop을 시작한다. 첫 번째 PowerShell에서 `$drive`를 서울 자료가 있는 `bike-ai`로 설정한다. 컨테이너에는 필요한 프로필만 복사해 읽기 전용으로 전달한다. 아래 예시는 기존에 없는 입력 폴더를 만든다.

```powershell
$inputs = Join-Path (Get-Location) 'data/api-average-input'
$profile = 'processed/bike/seoul/features/rental_profile/2025-07.parquet'
New-Item -ItemType Directory -Path (Split-Path (Join-Path $inputs $profile)) -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $drive $profile) -Destination (Join-Path $inputs $profile) -ErrorAction Stop
docker build -f Dockerfile.api --target average -t moduta-prediction:average .
docker run --rm -p 127.0.0.1:18222:8000 --mount "type=bind,src=$inputs,dst=/inputs,readonly" moduta-prediction:average --drive-root /inputs --tenant-id 001 --day 2025-07-02
```

두 번째 PowerShell에서도 `$drive`를 설정한다. 서울 API 벤치마크는 첫 자료 조회 전에 측정일을 사용 이력에 등록한다. 최종 시험에 개봉한 날짜는 측정할 수 없으며 측정 도중 실패해도 해당 날짜를 최종 시험에 사용할 수 없다. 측정에는 같은 날짜의 대여소 기준판·좌표·수용량, 정각 재고, 직전 60분의 10분 실적이 필요하다. 08시부터 10분 간격으로 26회 요청한다. 실제 10분을 기다리지 않는다. 출력은 새 파일만 허용한다.

```powershell
uv run --locked python -m ai_backend.api.benchmark --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --hour 8 --rounds 26 --port 18222 --output data/api22.json
```

첫 터미널에서 Ctrl+C로 종료한다. Docker 없이 [서울 앱](../../README.md#서울-full_plan-로컬-검증)을 직접 실행해도 같은 도구로 측정할 수 있다. 포트와 지자체, 날짜를 맞춘다. 호출 인증이 없어 공개 주소로 열지 않는다.

정책 F를 지정하면 API 시작 시 학습 체크포인트의 `predictor_version`과 실제 예측기를 대조한다. 모델 C는 학습에 사용한 모델 ID, 과거 평균은 알고리즘 판본이 일치해야 한다. 불일치하거나 기록이 없으면 시작을 중단한다. 검증 날짜별 피처와 프로필 체크섬은 응답용 판본에만 포함한다.

모델 C 또는 F가 필요하면 별도 `--target models` 이미지에 [앱 실행 인자](../../README.md#서울-full_plan-로컬-검증)를 전달한다. 기본 학습 라이브러리와 CPU용 강화학습 패키지, Docker 빌드 캐시와 가상 디스크까지 포함해 여유 공간을 먼저 확인한다. 지정한 모델과 해당 월 입력, 검증 매핑 등 필요한 자료만 컨테이너에 읽기 전용으로 연결하고 내부 경로를 사용한다. F 실행 기록은 컨테이너의 `/app/data/rebalancing_runs/` 아래에서 찾는다. 모델이 준비되지 않았을 때는 `average` 이미지만 사용한다.

## 결과 읽기

- `summary`는 전체 계획과 갱신을 나눠 기록한다. `publish_rate`는 전체 요청 중 모의 발행에 성공한 비율이다. HTTP 시간과 응답 바이트의 p50·p95·p100은 재시도 없이 성공한 요청에서, 총시간 분포는 실패를 포함한 모든 회차에서 구한다. p100은 최댓값이다.
- 유형별 요청이 없으면 `requests`는 0, `within_limits`는 `null`(미검증)이다. `combined_passed`는 FULL_PLAN과 TRUCK_TARGETS가 모두 통과한 경우만 참이다. 2회 이상 요청하면 한 센터의 계획 누락 등으로 갱신을 한 번도 실행하지 못한 경우에도 실패한다. `--rounds 1`은 최초 전체 계획만 점검하므로 `passed`가 참이어도 `combined_passed`는 거짓이다. 종료 코드는 `passed`를 따른다.
- 모델 F의 API 요청에는 일 예산과 잔액이 없다. 예산 미확인 상태에서는 마일리지 제안이 가능하며 실제 지급이 확정되지는 않는다. 이 결과를 예산 한도를 적용한 학습·검증과 같은 조건으로 해석하지 않는다. 잔액 전달과 미제공 시 제안 제한은 후속 API 설계에서 정한다.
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
