# 서울 따릉이 모델 C 학습·검증 인수인계서

2026-12-17 · v1.4 · F-PRED-02 · 서울 지도학습 · [PR #46](https://github.com/MoDuTa/ai-backend/pull/46) 병합본 `36f25ab` + 서울 로컬 변경분

**서울 6개 모델 실험은 월별 생성과 학습에서 모두 최대 예측 시간 120분을 선택한다.** 기본값 60분으로 실행하면 모델 4개가 나온다. [PR의 구간 정의](https://github.com/MoDuTa/ai-backend/blob/36f25aba618fdad9e6dd8bd0dd00b498442622dd/src/ai_backend/training/prediction_horizons.py)를 기준으로 한다.

| 사용 중인 코드 | 먼저 할 일 |
| --- | --- |
| `develop`의 PR #46 병합본만 사용 | 0-1의 기본 피처 학습으로 6개 모델 경로를 확인한다. 서울 추가 피처와 28일 경계 검사는 별도 변경분이다. |
| 서울 로컬 변경분까지 사용 | 0-3에서 2025년 1월 조합 C의 입력 22열·정답 6종을 확인하고 7월에 반복한다. 6월과 12월에는 Q02에서 추정 0건의 실제 제외 건수를 확인한다. |

**검증 범위** — 합성 자료로 30·60·120분 구간 경계와 추정 0건 처리를 검사한다. 서울 2025년 1월·7월의 T01 조합 C·F를 로컬에서 생성해 결측률과 정답 확보율을 확인했다. 연간 학습과 채점은 남아 있다. 팀원은 서울 피처와 추정 0건 v2 코드도 받아야 한다.

- **목표** — 10분마다 대여소별 30분·60분 뒤 재고와 확장 지표인 120분 뒤 재고를 계산한다. 서울 전 대여소를 함께 학습한 회귀 모델 6개가 대여·반납량을 예측한다. 재고는 시작 재고와 예측 이용량으로 환산한다. 부족·포화 등급과 마일리지 정책은 이 문서의 평가 범위 밖이다.
- **선정 기준** — 2025년 하반기 같은 실측 표본에서 60분 재고 MAE(대)를 비교한다. 2026년은 설정 확정 후 독립 평가에 사용한다.
- **버전 구분** — 실행 제목 예시는 `서울-v1.4-120m-T01-C-2025`다. 월·입력·정답 기준·최대 예측 시간이 같은 실행끼리 비교한다. 네 타깃 평균과 여섯 타깃 평균은 따로 기록한다.

| 최대 예측 시간 | 구간별 대여·반납 모델 수 | 이용량 누적 평가 | 실측 재고 평가 | 학습셋 루트 아래 위치 |
| --- | ---: | --- | --- | --- |
| 30분 | 2 | 30분 | 없음 | `horizon-30m/` |
| 60분 (기본) | 4 | 30·60분 | 60분 | 기존 `features-*/` |
| **120분** | **6** | **30·60·120분** | **60·120분** | `horizon-120m-v2/` |

구버전 8개 모델용 `horizon-120m/`은 보존한다. 이름을 바꾸거나 90분·8개 모델 실험을 이어서 실행하지 않는다. `120m-v2`는 예측 구간 구성의 버전이고, `estimated_zero_v2`는 서울의 추정 0건 처리 버전이다.

- **인계 범위** — 작성 시점에 새 피처 코드와 이 문서는 로컬 변경 상태였다. 팀원이 같은 변경을 받은 뒤 아래 파일·등록 ID 검사를 먼저 한다. 공유 Drive에 데이터가 있어도 로컬 코드가 자동으로 갱신되지는 않는다.

담당자 ______　검토자 ______　인계받은 커밋 ______　마지막 통과 케이스 ______　다음 작업 ______

**바로가기**　[첫 실행](#0-첫-실행) · [진행표](#작업-목록과-진행-순서) · [피처 조합](#피처-조합과-입력-열-수) · [실데이터 점검](#실데이터-점검표) · [학습 명령](#lightgbm-학습-명령) · [인계 목록](#담당자-교체-시-인계할-내용)

## 0. 첫 실행

### 현재까지 확인한 범위

| 항목 | 확인한 사실 | 다음 담당자의 확인 사항 |
| --- | --- | --- |
| 정제 입력 | 2022.01~2025.12의 10분 거래·정각 재고·0건 판정표 각 48개월, 평소 이용량 표 47개월 | 사용 월과 전후 월의 실제 파일·버전 확인 |
| 단독 피처 | T4와 인접 날씨는 2025.01, P-F와 N-D는 2025.01·07 로컬 검증 | T01 통합본의 결측·정답 대조 완료. 새 기준으로 월별 재생성 및 입력 시점 검토 필요 |
| 공유 학습셋 | 기존 공휴일·날씨 중심 조합 3종 중 추정 포함본은 `-estimated_zero_v1` | 새 조합용으로 다시 생성한다. v1 폴더 이름만 v2로 바꾸면 안 된다 |
| 재고 평가 | 기존 모델로 2025.02 평가 경로 검증 완료 | 2025.07~12 고정 표본과 새 후보 비교는 미실행 |
| 6개 모델 경로 | PR #46의 120분 코드·테스트 기준 | 실제 1·7월 T01 C·F 생성 완료. 나머지 월 생성·학습·채점 필요 |
| 운영 입력 | 과거 거래로 T4·N-D 계산 가능 | 예측 시점까지 실제로 들어오는 대여·반납 건수와 지연은 미확인. 직전 거래 없이 실행되는 C도 유지한다 |

검증 근거는 [서울 데이터 기록](seoul.md), 피처 이름과 열은 [서울 등록 파일](src/ai_backend/config/datasets.toml), 웹 조작은 [화면 검수 안내](Design.md), 환경 설정은 [README](README.md)를 참조한다. 아래 명령은 저장소 루트에서 같은 PowerShell 7 세션으로 실행한다. 웹으로 작업할 때는 `uv run --locked python -m ai_backend.ui.dashboard --drive-root "$drive"`로 시작해 서울의 데이터 목록·생성 → 학습 → 성능 검증 순으로 이동한다. 아래 예시의 `$sets`는 CLI에서 지정한 별도 폴더이므로 웹 기본 저장 위치와 구분한다. 웹 학습 탭 상단의 **최대 예측 시간**을 120분으로 맞춘다. 워크플로우와 원격 요청의 최대 예측 시간도 별도로 확인한다.

### 0-1. 환경과 경로

공유 [Google Drive](https://drive.google.com/drive/folders/1tqFR4yVqzIp7RrRGCpyzcSGCxguBHKby)에서 **`raw`와 `processed`가 바로 아래 있는 `bike-ai`**를 지정한다. 각자 읽을 수 있는 마운트 경로를 쓴다. 결과와 임시 연산에는 여유 있는 로컬 SSD의 짧은 경로를 사용한다. 2025년 한 달은 약 1,230만 행이다. 첫 달에 실제 출력 크기와 임시 공간 사용량을 확인하고 기간을 늘린다.

```powershell
git status -sb
git log -1 --oneline
uv sync --locked --python 3.13 --group dev
if ($LASTEXITCODE -ne 0) { throw '환경 구성 실패' }
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$drive = Read-Host '공유 Drive의 bike-ai 절대 경로'
$work = Read-Host '이번 실험 전용 로컬 작업 폴더 절대 경로'
$sets = Join-Path $work 'sets'
$sets120 = Join-Path $sets 'horizon-120m-v2'
$models = Join-Path $work 'models'
$env:MODUTA_SCRATCH_DIR = Join-Path $work 'temp'
$env:MODUTA_OPERATOR_ID = Read-Host '팀 실행자 ID'
$bike = Join-Path $drive 'processed\bike\seoul'
if (-not (Test-Path -LiteralPath (Join-Path $bike 'station\station_weather_grid_snapshots.csv'))) {
    throw 'bike-ai 경로와 Drive 연결을 확인하세요.'
}
New-Item -ItemType Directory -Force -Path $sets,$models,$env:MODUTA_SCRATCH_DIR | Out-Null
Get-PSDrive -PSProvider FileSystem | Select-Object Name,Free
```

- 로컬 결과만 만들 때 아래 생성 CLI를 사용한다. 웹이나 Prefect는 공유 가능한 결과를 Drive에 게시할 수 있다. 학습 CLI는 `--drive-root` 또는 환경변수 `MODUTA_DRIVE_ROOT`가 있으면 모델 공유를 시도한다. 공유 전 실행자·데이터 버전·`local_only`를 확인한다.
#### PR #46만으로 가능한 확인

기존 환경에서 위 `$py`를 사용한다. 다음 검사에는 공유 Drive가 필요 없다.

```powershell
& $py -c "from ai_backend.training.prediction_horizons import PredictionHorizon; h=PredictionHorizon(120); assert h.model_count==6 and h.dataset_folder=='horizon-120m-v2'; print(h.target_columns)"
if ($LASTEXITCODE -ne 0) { throw 'PR #46의 120분 코드 확인 필요' }
& $py -m pytest -q tests/test_prediction_horizons.py tests/test_target_horizons.py
if ($LASTEXITCODE -ne 0) { throw '구간·정답 검사 실패' }
```

공유 Drive에서 원본을 읽을 수 있으면 별도 작업 폴더에 기본 피처로 1월 학습·2월 검증을 진행한다. 전체 대여소 월별 작업이므로 여유 공간을 확인한다. `--features` 뒤에 값을 비워 기본 열만 생성한다. 이 결과는 피처 조합 C의 성능으로 보고하지 않는다.

```powershell
if ($env:MODUTA_DRIVE_ROOT) { throw '로컬 학습용 세션에서 자동 공유 설정을 확인하세요.' }
foreach ($ym in @('2025-01','2025-02')) {
    & $py -m ai_backend.features.build_monthly_dataset --drive-root $drive --output-dir $sets --region seoul --month $ym --max-minutes 120 --features
    if ($LASTEXITCODE -ne 0) { throw "$ym 기본 학습셋 생성 실패" }
}
& $py -m ai_backend.training.train_model_c --dataset-dir $sets120 --models-dir $models --max-minutes 120 --profile features-base --train-months 2025-01 --validation-start 2025-02 --validation-end 2025-02 --algorithm lightgbm --rounds 5 --inventory-dir (Join-Path $bike 'inventory') --rental-dir (Join-Path $bike 'rental_10min') --run-title '서울-v1.4-120m-기본-경로확인'
if ($LASTEXITCODE -ne 0) { throw '기본 피처 6개 모델 실행 실패' }
```

**기존 60분 자료 재사용** — 같은 피처·입력 버전의 월 폴더가 있으면 아래 명령으로 정답만 확장할 수 있다. 위 생성 절차와 둘 중 하나를 선택한다. `$sourceMonth`에는 60분 월 폴더를 지정한다. 피처를 독립 복사하므로 추가 공간이 필요하다. P-F·T4·N-D나 인접 날씨 처리 기준이 바뀌었다면 월별 생성부터 다시 한다.

```powershell
$sourceMonth = Read-Host '기존 60분 학습셋의 월 폴더 경로'
& $py -m ai_backend.features.upgrade_targets --drive-root $drive --source-dir $sourceMonth --output-dir $sets --max-minutes 120
if ($LASTEXITCODE -ne 0) { throw '정답 확장 실패. 원본 버전과 대상 경로 확인 필요' }
```

생성·확장과 Prefect CLI에는 `$sets`를 지정한다. 학습·튜닝 CLI에는 피처 조합의 바로 위 경로인 `$sets120`을 지정한다. 새 튜닝 실행에도 `--max-minutes 120`을 명시한다.

#### 서울 통합본 추가 확인

- [서울 인접 실황](src/ai_backend/features/seoul_weather.py), [P-F](src/ai_backend/preprocessing/rental_profile_pf.py), [T4](src/ai_backend/preprocessing/recent_usage_t4.py), [N-D](src/ai_backend/preprocessing/neighbor_usage_nd.py)가 없거나 다음 검사에서 ID가 누락되면 먼저 인계받은 코드 버전을 맞춘다.

```powershell
& $py -c "from ai_backend.features.registry import FEATURE_LABELS as f; from ai_backend.features.seoul_weather import WEATHER_POLICY; print(WEATHER_POLICY); print([f[k] for k in ('usual_pf','recent_t4','nd_sd','nd_od','nd_dc','pressure','srtm_elevation')])"
if ($LASTEXITCODE -ne 0) { throw '서울 피처 코드 또는 등록 설정 누락' }
& $py -m pytest -q tests/test_monthly_feature_selection.py tests/test_rental_status.py tests/test_inventory_benchmarks.py -k 'seoul_weather or pf_ or t4_ or nd_uses or split_guard or estimated_zero_guard or upgrade_retains or status_opt_in or inventory_baselines or pressure_hourly or srtm_optional'
if ($LASTEXITCODE -ne 0) { throw '관련 테스트 실패. 실패한 테스트와 로그를 기록하세요.' }
```

### 0-2. 입력이 없을 때 찾을 위치

경로는 `bike-ai/` 기준이다. `{월}`은 YYYY-MM, `{년}`은 YYYY다. 먼저 [월별 입력 판정](src/ai_backend/features/monthly_inputs.py)에서 해당 월의 파일과 의존 자료가 인정되는지 확인한다.

| 용도 | 상대 경로 | 확인할 경계 |
| --- | --- | --- |
| 대여소·거치대 | `processed/bike/seoul/station/`의 `station_weather_grid_snapshots.csv`·`station_capacity_snapshots.csv` | 기준월 첫날과 게시 다음 날 중 늦은 날부터 적용 |
| 거래·재고 | `processed/bike/seoul/rental_10min/{월}.parquet`·`processed/bike/seoul/inventory/{월}.parquet` | 거래 전월 마지막 1시간·다음 달 첫 110분, 검증 구간 안에서 다음 달 00시·01시 재고 확인 |
| P-F·출퇴근 | 위 거래 이력 최대 112일 + `processed/bike/seoul/features/rental_profile/{월}.parquet` | P-F는 생성 중 계산한다. `commute`는 별도 프로필의 원본 버전과 근거 기준이 일치해야 한다 |
| 공휴일·기상 | `raw/calendar/holiday/{년}.json`, `processed/weather/` 아래 `observation_hourly/`·`precipitation_type_hourly/`·`sea_level_pressure_hourly/` | 1월 1일 00시에는 전년 12월 31일 23시 관측도 필요 |
| 고도 | `processed/bike/seoul/station_elevation/srtm/station_elevation.parquet` | NASA SRTM만 사용. 기준판·좌표 일치 및 유효 상태 확인 |
| 추정 포함 정답 | `processed/bike/seoul/rental_status_10min/v1/{월}.parquet` | 서울 통합본에서 판정표 v1으로 정답 v2 생성 여부를 확인한다. 다음 달 거래가 있으면 해당 판정표도 확인 |
| N-D | `processed/bike/seoul/mappings/` 아래 `sd/{월}.parquet`·`od/{월}.parquet`·`dc/{월}/neighbors.parquet` | 거래는 자기 대여소와 동일한 10분 집계 사용. SD는 기준판, OD·DC는 해당 월 이전 이력 사용 |

#### T01 생성 전 입력 루트 분리

기록 기준과 확인 기준은 같은 피처 조합명을 사용한다. 출력 폴더만 나누면 같은 정답이 만들어질 수 있다. 0-3 실행 **전에** 아래처럼 기준별로 빈 로컬 작업 폴더를 준비하고 0-1의 `$work`에 지정한다. 각 폴더의 `inputs/`에 위 표의 조합 C 입력과 재고 검증 자료를 `bike-ai/` 기준 상대 경로 그대로 복사한다. 이전 112일의 거래 이력, 월 경계 자료와 고도 출처 명세까지 같은 판본을 쓴다. 공유 Drive의 파일은 지우거나 이름을 바꾸지 않는다.

| 실험 | 로컬 입력 예시 | `processed/bike/seoul/features/`에 둘 근거 |
| --- | --- | --- |
| T01-recorded | `T01-recorded/inputs/` | 아래 두 파일 모두 제외 |
| T01-confirmed | `T01-confirmed/inputs/` | `station_operation_intervals.parquet`와 `rental_collection_intervals.parquet` 모두 포함 |

두 근거를 모두 확보하지 못하면 confirmed 실험은 보류한다. 한 파일만 있어도 생성기는 기록 기준으로 처리하므로 아래 검사는 중단하도록 했다. `commute`용 `features/rental_profile/`은 복사하지 않고 각 입력에서 다시 만든다. 다음 명령은 0-1을 마친 뒤 실행한다.

```powershell
$t01Basis = 'recorded'  # 두 번째 실행은 별도 작업 폴더에서 'confirmed'
if ($t01Basis -cnotin @('recorded','confirmed')) { throw 'T01 기준 확인 필요' }
$drive = (Resolve-Path -LiteralPath (Join-Path $work 'inputs') -ErrorAction Stop).Path
$bike = Join-Path $drive 'processed\bike\seoul'
foreach ($file in @('station_operation_intervals.parquet','rental_collection_intervals.parquet')) {
    $found = Test-Path -LiteralPath (Join-Path $bike "features\$file") -PathType Leaf -ErrorAction Stop
    if ($found -ne ($t01Basis -eq 'confirmed')) { throw "$file 근거 구성 확인 필요" }
}
& $py -m ai_backend.preprocessing.rental_profile --drive-root $drive --from-month 2025-01 --to-month 2025-12
if ($LASTEXITCODE -ne 0) { throw '출퇴근 프로필 생성 실패' }
```

이후 0-3에서 위 `$drive`를 유지하고 `--include-estimated-zeros` 없이 생성한다. 첫 달의 `manifest.json`에서 `target_basis`를 확인한 뒤 같은 입력 루트로 나머지 월을 생성한다. 학습 단계의 `$t01Basis`는 이 기준을 검사하는 값이다.

#### Q02·T02 판정표 준비

T02에 쓸 원본의 운영·수집 근거 두 파일을 먼저 확인한다. **둘 다 있으면 T01-confirmed, 하나라도 없으면 T01-recorded**와 비교한다. 원본에 하나만 있으면 기록 기준 로컬 사본에서 둘 다 제외한다. 짝이 되는 T01의 로컬 `inputs/`를 Q02와 T02에도 그대로 쓴다. 서로 다른 기준을 섞으면 확인된 빈 구간의 처리 때문에 `commute_net_inflow`까지 달라질 수 있다.

Q02의 추정 포함 검사 전에는 이 로컬 입력에 맞춰 판정표 v1을 만든다. 공유본의 판정표를 그대로 복사하지 않는다. 대여소 기준판과 판정 월의 거래·정각 재고, 확보한 전월 거래와 다음 달 거래·재고까지 먼저 준비한다. 다음 달 거래가 월말 정답에 쓰이면 다음 달 판정표도 필요하다. 예를 들어 6월은 7월까지, 12월은 2026년 1월 거래가 있으면 그 달까지 준비한다.

```powershell
# 0-2에서 선택한 로컬 입력만 사용한다. 기존 판정표가 있으면 자동 교체하지 않는다.
if ($drive -ne (Resolve-Path -LiteralPath (Join-Path $work 'inputs') -ErrorAction Stop).Path) { throw '로컬 입력 루트 확인 필요' }
foreach ($ym in @('2025-06','2025-12')) {
    $next = ([datetime]::ParseExact("$ym-01", 'yyyy-MM-dd', $null)).AddMonths(1).ToString('yyyy-MM')
    $last = if (Test-Path -LiteralPath (Join-Path $drive "processed/bike/seoul/rental_10min/$next.parquet") -PathType Leaf -ErrorAction Stop) { $next } else { $ym }
    & $py -m ai_backend.preprocessing.rental_status --drive-root $drive --from-month $ym --to-month $last
    if ($LASTEXITCODE -ne 0) { throw "$ym 판정표 생성 실패" }
}
```

T02를 12개월로 확장할 때는 나머지 월도 같은 기준으로 준비한다. 월별 생성기가 판정표의 `has_evidence`와 입력 체크섬을 거부하면 누락 자료와 근거 구성을 확인한 뒤 새 로컬 사본에서 다시 생성한다. T01에는 추정 옵션을 끄고 T02에만 `--include-estimated-zeros`를 추가한다.

### 0-3. 서울 통합본으로 2025년 1월 조합 C 생성

```powershell
$A = @('holidays','weather','precipitation')
$B = $A + @('month','season','weekend','capacity','usual_pf','commute')
$C = $B + @('pressure','srtm_elevation')
$D = $C + @('recent_t4')
$F = $D + @('nd_sd','nd_od','nd_dc')
$month = '2025-01'
& $py -m ai_backend.features.build_monthly_dataset --drive-root $drive --output-dir $sets --region seoul --month $month --max-minutes 120 --features @C
if ($LASTEXITCODE -ne 0) { throw "$month C 생성 실패" }
```

`--features`에는 선택 ID만 전달한다. 대여소·요일·시간대는 자동으로 붙는다. `@C`는 위 배열을 명령 인자로 펼치는 PowerShell 문법이다. 피처 옵션을 생략하면 이 문서의 C와 다른 기본 조합이 생성된다. 새 C·F는 기상·기압 정책을 구분하는 `-wx2-pa1`이 조합명에 붙는다. 이전 폴더를 옮기거나 이름을 바꾸지 말고 아래 명령으로 계산한 경로에 대상 월을 생성한다.

```powershell
$caseProfile = & $py -c "import sys; from ai_backend.features.dataset_catalog import feature_profile; print(feature_profile(tuple(sys.argv[1:])))" @C
if ($LASTEXITCODE -ne 0) { throw '피처 조합명 확인 실패' }
$folder = Join-Path (Join-Path $sets120 $caseProfile) $month
$meta = Get-Content -LiteralPath (Join-Path $folder 'manifest.json') -Raw -Encoding utf8 | ConvertFrom-Json
$q = Get-Content -LiteralPath (Join-Path $folder 'quality.json') -Raw -Encoding utf8 | ConvertFrom-Json
$meta | Select-Object month,dataset_id,max_minutes,target_columns,feature_groups,target_basis,feature_rows,target_rows,weather_lag_minutes
$q | Select-Object key_check,missing_feature_days,missing_target_days,matched_target_rows
$q.feature_missing
$q.target_coverage
& $py -c "import sys,json; from pathlib import Path; import pyarrow.parquet as pq; from ai_backend.training.prediction_horizons import PredictionHorizon; folder=Path(sys.argv[1]); h=PredictionHorizon(120); m=json.loads((folder/'manifest.json').read_text(encoding='utf-8')); assert m['max_minutes']==120 and tuple(m['target_columns'])==h.target_columns; assert set(h.target_columns).issubset(pq.read_schema(folder/'targets.parquet').names)" $folder
if ($LASTEXITCODE -ne 0 -or @($meta.target_columns).Count -ne 6) { throw '서울 6종 정답을 확인 필요.' }
& $py -c "import sys; from pathlib import Path; from ai_backend.training.model_c_data import feature_columns; cols=feature_columns([Path(sys.argv[1])]); print(len(cols),cols); assert len(cols)==22" (Join-Path $folder 'features.parquet')
if ($LASTEXITCODE -ne 0 -or $q.key_check -ne 'passed' -or $q.dataset_id -ne $meta.dataset_id) { throw '열 수, 키 또는 버전 불일치' }
```

1. `$folder`에 `features.parquet`·`targets.parquet`·`manifest.json`·`quality.json` 네 파일이 있어야 한다. 실제 모델 열 수는 `prediction_at_kst`와 `snapshot_month`를 제외한다. `station_no`는 모델 입력에 포함한다. 2025.01 기존 기준판의 피처 행 수는 12,340,512행이다. 다르면 누락 일자와 기준판 버전을 확인한다.
2. `target_basis`가 선택한 T01 기준(기록 또는 확인)인지, `usual_pf.basis`가 `recorded_nonempty_pf_v1`인지 확인한다. 기상은 `weather_fallback.policy=seoul_hourly_repair_v2`, 기압은 `pressure_release.fallback=previous_hour_v1`을 사용한다. 예상하지 못한 누락 일자, 타깃 유효 건수 0, 열 전체 결측은 사유를 확인한 뒤 진행한다. `target_rows`와 타깃별 유효 건수는 다를 수 있다.
3. `$month`를 `2025-07`로 바꾸고 생성·검사를 반복한다. 두 달에 `--features @F`도 따로 생성해 Q03을 진행한다. 이때 조합명 계산에도 `@F`를 사용하고 기대 열 수를 65로 바꾼다. F에는 T4와 세 N-D가 모두 들어 있다.
4. Q02는 `2025-06`·`2025-12`의 C부터 확인한다. 각 월에 기본 명령과 `--include-estimated-zeros`를 추가한 명령을 한 번씩 실행한다. 추정 포함은 아래 Q02의 서울 통합 조건이 충족된 경우에만 실행한다. 후자의 폴더명은 `$caseProfile` 뒤에 `-estimated_zero_v2`가 붙는다. 이미 생성한 월은 입력 버전과 품질 확인 후 재사용한다. 재생성할 때는 새 출력 폴더를 지정하고 기존 결과를 보존한다.

## 작업 목록과 진행 순서

| 순서 | 작업 | 완료 기준 | 현재 상태 |
| --- | --- | --- | --- |
| 1 | Q01 재고 평가 | 2025.02 독립 집계와 일치, 중복·메모리 오류 0건 | 기존 60분 통과, 120분 별도 확인 |
| 2 | Q02 추정 0건 경계 | 28일 경계 검사, 구버전 혼용 방지, 실제 제외 건수 확인 | 세 구간 코드 통합, 실데이터 제외 건수 확인 대기 |
| 3 | Q03 입력 점검 | 2025.01·07 C·F의 월초·기준판 변경일·월말 대조 | 부분 확인. 7월 날씨와 원본 시각 검토 필요 |
| 4 | Q04 표본 고정 | 2025.07~12 재고·거래 평가 키와 월별 건수·해시 저장 | 대기 |
| 5 | B01·B02 기준선 | 재고 유지와 과거 순유입 기준을 전체 및 공통 키에서 구분 | 대기 |
| 6 | T01·T02 정답 비교 | C 22열, LightGBM, 6개월 학습으로 추정 0건 채택 결정 | 대기 |
| 7 | M01~M08 → F01~F16 | 알고리즘 4종과 직전 거래 유무 비교 후 피처 선택 | 버스 포함 G4 보류 |
| 8 | P01~P04 → H01~H04 | 학습 기간 비교, 튜닝, 전체 재학습 후 설정 고정 | 대기 |
| 9 | S01~S03 | 2026년 입력 준비, 독립 평가, 인계 | 원본 일부 확보, 월별 정제 필요 |

**첫 실행 이후**에는 Q02·Q03에서 확인한 C 조합을 2025.01~12로 확장한다. 기록 기준을 먼저 준비하고 추정 포함 v2는 Q02 통과 후 별도 생성한다. Q04 키를 고정한다. 학습·검증은 각각 6개월이다. 초기 실험에서는 2022~2025년 전체 조합을 한꺼번에 만들지 않는다.

## 실행 방법

- 각 항목의 체크박스는 결과와 증빙을 기록한 뒤 체크한다. 판정란에는 통과 / 실패 / 보류 / 제외 중 하나를 쓴다.
- 실험을 정상적으로 마치면 성능이 낮아도 통과다. 모델 채택 여부는 단계별 결정란에 따로 남긴다. 실패·보류·제외 시 사유와 다음 조치를 적는다.
- 같은 데이터와 설정으로 이미 실행했다면 기존 Run ID를 연결한다. 다시 실행할 때는 기존 행을 보존하고 새 행을 추가한다.
- 각 단계의 표에는 핵심 결과를 적고, 상세 수치와 로그는 마지막의 실행 기록 양식이나 MLflow 링크로 남긴다. 빈칸은 미기록이며 0을 뜻하지 않는다.

## 공통 실험 조건

| 구분 | 기간(KST) | 적용 원칙 |
| --- | --- | --- |
| 선행 이력 | 2022.01~12 | 평소 이용량과 OD·DC의 이력 확보 |
| 예비 학습 | 2025.01~06, 6개월 | T·M·F 공통. 축소 시 같은 키로 다시 실행 |
| 기본 장기 학습 | 2023.01~2025.06, 30개월 | P03 기준. H04에서는 P에서 선정한 기간 사용 |
| 검증 | 2025.07~12, 6개월 | 피처·알고리즘·파라미터 선정에 사용 |
| 독립 테스트 | 2026년 중 자료가 갖춰진 기간 | 1~6월 우선 검토. 평가 전 실제 대상 월과 제외 사유 확정 |

대여소 × 기준 시각 한 행의 같은 입력으로 여섯 회귀 모델을 각각 학습한다. 앞 구간의 실제 이용량을 다음 모델에 입력하지 않는다. 시간 경계는 시작 포함, 종료 제외다.

| 기준 시각 이후 | 대여 정답 | 반납 정답 | 필요한 10분 칸 |
| --- | --- | --- | --- |
| 0~30분 | `target_rental_0_30` | `target_return_0_30` | 3개 |
| 30~60분 | `target_rental_30_60` | `target_return_30_60` | 3개 |
| 60~120분 | `target_rental_60_120` | `target_return_60_120` | 6개 |

세 번째 모델 쌍의 정답은 마지막 한 시간의 건수다. 선택한 `target_basis`에서 유효한 칸이 한 개라도 부족하면 해당 구간만 NULL로 둔다. 모델별로 자기 정답이 있는 행을 사용한다. 첫 두 구간을 합쳐 60분, 세 구간을 합쳐 120분 누적 이용량을 구하고 각 행에서 실제 누적량과 비교한다.

- 30분 재고 = max(0, 시작 재고 + 첫 구간 반납 예측 − 첫 구간 대여 예측)
- 60분 재고 = max(0, 시작 재고 + 두 구간 반납 예측 합 − 두 구간 대여 예측 합)
- 120분 재고 = max(0, 시작 재고 + 세 구간 반납 예측 합 − 세 구간 대여 예측 합)
- 여섯 이용량 예측은 각각 음수를 0으로 제한한다. 60분·120분 재고는 각각 시작 재고에서 계산하고 마지막에 한 번만 하한을 적용한다. 예를 들어 시작 1대, 첫 구간 순변화 −3대, 둘째 구간 +4대라면 60분 예측은 2대다.
- 60분 재고 평가에는 시작 정각과 60분 뒤에 모두 실측이 있는 대여소를 쓴다. 거래 정답 유무 때문에 재고 평가 대상을 줄이지 않는다. 정각 자료로 30분 재고는 평가하지 않는다. 120분 재고는 시작과 120분 뒤 실측만 필요하다. 60분 뒤 실측이 없어도 평가한다. B01·B02 공통 표본은 60분과 120분을 각각 산출한다.
- 비교마다 같은 대여소·시각 키에서 MAE와 RMSE를 구한다. 전체 대상 중 예측 성공 비율과 공통 표본 수를 함께 기록한다. 6개월 통합 MAE는 전체 절대오차 합을 전체 표본 수로 나눈다.
- 주 지표는 60분 재고 MAE(대)다. 전체 실측 키에서 후보끼리 순위를 매기고, 세 방법 공통 키에서 B01·B02와 비교한다. 오차가 비슷하면 RMSE, 월별·출퇴근 성능, 예측 가능 비율, 입력 수급과 추론 비용을 검토한다.
- 규칙 대비 개선율(%) = (규칙 MAE − 후보 MAE) ÷ 규칙 MAE × 100. 분모가 0이면 미산출한다. 편향은 예측−실측의 평균이다. ±1대·±2대 적중률은 반올림 전 절대오차가 각각 1·2 이하인 비율이다.
- 키는 `station_no × prediction_at_kst`다. 재고 관측률은 양쪽 실측 키 수 ÷ 정각 후보 수, 예측률은 유효 예측 수 ÷ 고정 평가 키 수다. 월별 RMSE의 단순 평균 대신 전체 제곱오차 합과 표본 수로 통합 RMSE를 계산한다. 표본 0건, 메모리 오류, 누락 월이 있으면 원인을 확인할 때까지 채택을 보류한다.

## 피처 조합과 입력 열 수

**모델 C**는 여섯 개의 회귀 모델을 쓰는 예측 구조다. 아래 **조합 C**는 그 모델에 넣을 입력 중 하나다. 열 수는 [모델 입력 판정](src/ai_backend/training/model_c_data.py)과 [등록 설정](src/ai_backend/config/datasets.toml) 기준이다. 각 행은 앞선 조합을 상속하고 표에 적힌 ID만 추가한다.

| 조합 | 기준 | 선택 ID | 모델 입력 열 수 | 확인하려는 효과 |
| --- | --- | --- | ---: | --- |
| A | 자동 5열 | `holidays weather precipitation` | 13 | 대여소·시간·공휴일·날씨 |
| B | A | `month season weekend capacity usual_pf commute` | 20 | 달력·거치대·평소 이용·출퇴근 |
| C | B | `pressure srtm_elevation` | 22 | 서울 기압과 대여소 고도. 직전 거래가 없어도 실행 |
| D | C | `recent_t4` | 31 | 자기 대여소의 직전 이용량과 거래 발생 칸 수 |
| E1 | D | `nd_sd` | 41 | 거리 이웃 |
| E2 | D | `nd_od` | 41 | 이동 이력 이웃 |
| E3 | D | `nd_dc` | 45 | 수요 상관 이웃 |
| F | D | `nd_sd nd_od nd_dc` | 65 | 세 종류의 이웃을 함께 사용 |
| G1 | F | `subway` | 67 | 지하철 승하차 |
| G2 | F | `events` | 66 | 주변 행사 수 |
| G3 | F | `subway events` | 68 | 지하철과 행사 |
| G4 | G3 | `bus` | 70 | 버스 자료 확보 전 보류 |

### 기존 방식과 나란히 비교하는 조합

새 방식은 결측을 처리하는 실험 후보이며 모델 성능 우위는 아직 확인하지 않았다. 아래 비교에서는 공휴일·날씨 보완 규칙, 학습과 검증 기간, 알고리즘, 정답 기준을 맞춘다. v1.1에서 생성한 파일을 그대로 섞지 않는다.

| 비교 조합 | 만드는 방법 | 열 수 | 비교 쌍 |
| --- | --- | ---: | --- |
| C0 | C의 `usual_pf`를 빼고 `usual_rentals usual_returns`를 넣는다 | 22 | C0 ↔ C로 평소 이용량 방식만 비교 |
| D0 | C에 `rental10 return10 rental30 return30 rental60 return60`을 추가한다 | 28 | D0 ↔ D로 직전 이용량 방식 비교 |
| F0 | D에 `sd od dc`를 추가한다 | 49 | F0 ↔ F로 이웃 이용량 방식 비교 |

D0·F0은 기존 직전 이용량 정제본과 매핑 입력이 필요하다. 동일한 뜻의 기존 열과 새 열을 한 실험에 중복 선택하지 않는다. 기존 열과 새 열의 수가 같아도 정의와 원본 버전은 확인한다.

### 결측과 시각을 확인하는 방법

| 묶음 | 생성 규칙 | 검사할 값 |
| --- | --- | --- |
| P-F 2열 | 월 시작 직전 8주의 같은 요일·10분 칸을 우선한다. 같은 평일/주말의 앞뒤 10분까지 보조 표본을 찾고, 추가 표본이 3개 미만이면 최대 16주로 확장한다. 원래 표본은 중복 집계하지 않고 보조 표본 가중치는 최대 3이다. | 거래가 발생한 칸만 사용한다. 해당 방향의 0은 보존하고 표본이 전혀 없으면 NULL이다. `usual_pf.end_exclusive`는 대상 월 첫날이다. |
| T4 9열 | 예측 직전 10·30·60분에 거래가 기록된 칸만 합산한다. 대여·반납 합계 6열과 거래 발생 칸 수 3열이다. | `recorded_slots_10m`, `recorded_slots_30m`, `recorded_slots_60m` 범위는 각각 0~1·0~3·0~6이다. 칸 수가 0이면 두 합계는 NULL이다. 반납만 기록된 칸의 대여량은 0이다. |
| N-D 34열 | 이웃별 T4를 모아 대여·반납 합계 18열, 참여 이웃 수 12열, 전체 매핑 수 4열을 만든다. DC는 대여와 반납의 이웃이 다르다. | 참여 이웃이 없을 때 합계는 NULL이다. 매핑 부재와 거래 미발생을 구분한다. `neighbor_nd.basis`는 `recorded_neighbor_t4_v1`이고 `quality.json`의 `neighbor_coverage`도 확인한다. |
| 기상 5열과 기압 | 1시간 공개 시차를 유지한다. 기온·강수량·강수형태는 동시각 인접 우선, 습도·풍속은 직전 실황 우선이다. 해면기압은 서울 108번의 직전 원본만 허용한다. | [월별 보완 기준](README.md)과 `weather_fallback.policy=seoul_hourly_repair_v2`를 확인한다. 북부 두 격자의 고정 후보는 `stations`, 일반 격자는 `hourly`, 기압은 `pressure_previous_hours`에 기록된다. 보완값을 다시 전파하지 않는다. |

**시각 예시** — 07:40 행의 T4 30분은 07:10 이상 07:40 미만이다. 07:10에 대여 1건, 07:30에 반납 2건이 있고 07:20에 기록이 없다면 대여 1·반납 2·기록 2칸이다. 실황은 06:00이다. 정답은 07:40~08:10, 08:10~08:40, 08:40~09:40 세 구간이며 각 구간의 끝은 제외한다.

**운영 후보 구분** — D부터는 직전 거래가 필요하다. 실시간 재고 스냅샷만으로 동시 대여·반납과 재배치를 구별할 수 없다. 실제 수신 시각을 기준으로 10분 잠정치와 확정치의 오차·누락을 확인하기 전까지 C를 유지한다. 지하철은 직전 56일의 유효값을 확인한다. 2025년 하반기 버스 이력은 부족해 G4를 보류한다. 행사 일정을 당시 알 수 있었는지 확인하기 전에는 G2·G3를 탐색 결과로만 보고한다.

## 알고리즘별 초기 설정안

아래 값은 비교용 제안이다. 플랫폼 허용 범위와 실제 적용된 파라미터를 실행 로그에서 확인한다. 지원하지 않는 값은 변경 이유를 기록한다. 가능한 경우 난수 시드는 42로 고정한다.

| 코드 | 알고리즘 | 손실·반복 | 나머지 초기 설정 |
| --- | --- | --- | --- |
| L | LightGBM | regression, 120회 | learning_rate=0.05, num_leaves=63, max_depth=8, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1 |
| X | XGBoost | reg:squarederror, 120회 | learning_rate=0.05, max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1, tree_method=hist |
| Cb | CatBoost | RMSE, 120회 | learning_rate=0.05, depth=6, l2_leaf_reg=5, random_strength=1 |
| R | Random Forest | squared_error, 100개 트리 | max_depth=16, min_samples_leaf=50, max_features=0.7, bootstrap=True, max_samples=0.5 |

LightGBM의 기본 손실은 regression_l1이므로 제안한 regression을 명시한다. min_child_samples는 min_data_in_leaf와 같은 설정이다. Random Forest의 min_samples_split은 현재 플랫폼 설정에서 제외한다.

## 1. 평가 환경 점검

기존 공유 실행 6건에서 재고 표본이 0건으로 보고됐다. Q01은 기존 4종 모델로 평가 경로만 점검한다. 기존 실행 결과는 유지한다. Q01~Q04를 통과한 뒤 검증 6개월의 성능을 비교한다.

- [x] **Q01 · 재고 평가 복구** — 2025.02를 대여소 200곳씩 나눠 처리한다. 정각 후보 수와 중복을 확인하고 시작·종료 재고가 모두 있는 키 수를 독립 SQL 집계와 대조한다.
- [ ] **Q02 · 시간 경계 검사** — 각 구간의 종료 시각이 분할 경계 이하인 정답만 사용한다. 재고 종료 관측은 경계 미만이어야 한다. 학습과 검증을 나누고 각 연속 월 묶음의 끝을 따로 확인한다. 추정 0건의 추가 검사는 아래 실데이터 점검표에 따른다.
- [ ] **Q03 · 입력 시점 검사** — 대여소 기준판은 게시 다음 날부터, 직전 실적은 예측 시각 미만, 실황·기압은 시각을 정각으로 내리고 1시간 전까지 사용한다. 예를 들어 07:40이면 06:00이다. OD·DC는 적용 월 직전 최대 12개월만 사용한다. 이웃 이용량은 현재 시각 직전의 실적만 사용한다.
- [ ] **Q04 · 검증 표본 고정** — 2025.07~12 월별로 ① 60분·120분별 시작·종료 실측 재고 키 ② 그중 B02가 계산되는 세 방법 공통 키 ③ 여섯 타깃별 기록 기반 실측 키를 분리해 저장한다. 60분 이용량은 방향별 두 구간이 모두 실측인 키에서 평가한다. 120분은 세 구간이 모두 실측이어야 한다. 재고는 거래 정답으로 필터링하지 않는다. 월별 건수, 중복 0건, 파일 해시와 버전을 확인한다. 저이용·고이용 기준은 예비 학습 기간에서 정하고 고정한다.

| ID | 실제 결과·건수 | 증빙 링크 | 판정·조치 |
| --- | --- | --- | --- |
| Q01 | 1,849,773건 일치, 중복·메모리 오류 0건 | 독립 집계와 대조 | 2025.02 통과 |
| Q02 | 구간별 종료 경계와 추정 0건 28일 검사 | PR의 `tests/test_prediction_horizons.py` 및 로컬 [추정 검사](tests/test_rental_status.py) | 세 구간 회귀 검사와 실제 제외 건수 구분 |
| Q03 | T01 C·F 공통 피처와 정답 전 행 일치 | [실데이터 기록](seoul.md) | 부분 확인. 7월 8일 보완 확인. 전체 월 재생성 필요 |
| Q04 |  |  |  |

### Q01 실데이터 점검 기록 · 2026.12.16

기존 LightGBM `run-20261206-220913-b86693c8`와 2025.02의 기존 피처 14열을 로컬에서 재평가했다. DuckDB 2GB·4스레드, 대여소 200곳 단위로 약 73초가 걸렸다. 2월 28일 23시의 종료 재고는 다음 달이므로 제외했다. 정각 후보 1,855,986건, 키 중복 0건, 양쪽 실측 1,849,773건(99.67%)이다. 평가 코드와 별도 SQL에서 표본 수가 일치했다. 2025년 하반기 후보 선정과 2026년 독립 테스트는 아직 진행하지 않았다.

| 평가 범위 | 방법 | N | MAE(대) | RMSE(대) | 편향(대) | ±1대 | ±2대 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 전체 실측 | 기존 모델 C | 1,849,773 | 1.300 | 2.172 | −0.120 | 57.01% | 80.98% |
| 공통 | 기존 모델 C | 120,263 | 2.743 | 4.296 | +0.125 | 30.13% | 53.14% |
| 공통 | B01 | 120,263 | 3.219 | 5.182 | −0.055 | 40.05% | 57.95% |
| 공통 | B02 | 120,263 | 3.250 | 4.638 | +0.286 | 30.08% | 48.35% |

공통 키는 전체 실측의 6.50%다. 이 범위에서 기존 모델의 MAE는 B01보다 14.80%, B02보다 15.62% 낮지만 ±1대와 ±2대 적중률은 B01이 높다. 공통 키에 거래가 활발한 시간이 더 많이 포함될 수 있다. 전체 실측에서 B01과 모델 C를 별도로 비교하고, B02 비교 결과의 적용 범위를 명시한다.

**결정 기록**　평가셋 ID ______　월별 표본 수 링크 ______　진행 가능 여부 ______

### 실데이터 점검표

**Q02의 공통 검사** — PR #46은 [구간별 종료 시각](https://github.com/MoDuTa/ai-backend/blob/36f25aba618fdad9e6dd8bd0dd00b498442622dd/src/ai_backend/training/model_c_data.py)을 기준으로 `stage_month`에서 각 정답을 독립적으로 제외한다. 여섯 정답이 모두 NULL인 행만 학습·이용량 평가 대상에서 빠진다. 생성 시점의 `quality.json`과 분할 후 유효 건수를 구분한다.

**T02 추가 조건** — 서울 통합본은 `-estimated_zero_v2`에서 구간별 마지막 추정 시각을 검사한다. 기존 v1 추정 학습셋은 재생성한다. v2의 60분 학습셋은 피처와 입력 버전이 동일할 때 `upgrade_targets`로 확장할 수 있다. 신규 120분 생성본과 확장본의 첫 두 구간 정답·추정 시각, 셋째 구간의 여섯 칸 합계와 마지막 추정 시각을 대조한다. 아래 세 번째 열은 T02에만 적용한다.

| 구간 | 종료 경계 KST | 마지막 추정 칸 제외 시작 | 확인할 예 |
| --- | --- | --- | --- |
| 2025.01~06 학습 | 2025-07-01 00:00 | 2025-06-03 00:00 | 06-30 23:00의 60분 거래 종료는 허용한다. 23:10과 23:30에는 첫 구간만 남고 23:40은 모두 제외한다. |
| 2025.07~12 검증 | 2026-01-01 00:00 | 2025-12-04 00:00 | 12-31 23:00의 60분 거래 종료는 허용한다. 같은 시각의 재고 평가는 제외한다. |
| 120분 경계 검사 | 2025-07-01 00:00 | 2025-06-03 00:00 | 06-30 22:00의 120분 거래 종료는 허용하고 재고 평가는 제외한다. 22:10은 앞 두 구간만 허용한다. |

1. C의 기록 기준과 추정 포함 v2에서 `station_no × prediction_at_kst`로 피처를 대조한다. 열·값·결측 위치 차이와 기록 기준에서 유효했던 타깃의 변경은 각각 0건이어야 한다. 입력 기준을 바꿔서 추가로 생긴 정답은 따로 센다.
2. 기준 시각에 각각 30·60·120분을 더해 종료 경계를 넘는 구간만 NULL로 둔다. T02에서는 `last_estimate_0_30`, `last_estimate_30_60`, `last_estimate_60_120`을 별도로 확인한다. 마지막 추정 시각에 28일을 더한 값이 경계 이상이면 그 구간의 대여·반납만 제외한다.
3. 타깃별로 기간 조건 통과 N, 추정 경계 제외 N, 남은 N을 기록하고 `stage_month` 반환값과 대조한다. 월별 생성 파일을 나눴다는 이유로 같은 연속 학습 기간의 경계를 매달 초기화하지 않는다. 기록 기준 T01은 추정 제외 N을 0으로 기록한다.

**Q03.** 월초 00:00과 00:50, 기준판 교체 전후, 월말 23:00과 23:50의 동일 대여소를 추출한다. 1월에는 1월 17일 교체와 전년 12월 관측을 포함한다. 7월에는 전월 말 거래가 이어지는지 확인한다. 월초 입력 누락은 `recent_t4.previous_month_available`와 `neighbor_nd.previous_month_available`에서 확인한다. 다음 달 원본이 없으면 월말의 완성되지 않은 정답을 결측으로 유지한다.

| 단독 검증에서 확인한 값 | 재검사 방법 |
| --- | --- |
| T4 2025.01의 10·30·60분 합계 확보율 18.41%·37.33%·52.00% | 세 구간의 기록 칸 수가 양수인 행 비율을 비교한다 |
| P-F 두 열의 결측률 2025.01 2.90%, 07 2.62% | 열별 `feature_missing` 확인 |
| N-D 2025.01·07 각각 102개 집계 검사 불일치 0건 | 이웃 수, 합계, 유효한 0과 NULL을 매핑·거래 원본과 대조한다 |
| 날씨 2025.01 대상 10곳 44,640개 10분 행 보완, 전체 기상 5종 결측 0건 | 7,440 대여소·시간에 6을 곱한 값이다. 항목별 보완 수를 더해 행 수로 세지 않는다 |

위 수치는 같은 원본 버전에서 대조할 참고값이다. 7월 전체 피처 후보는 12,353,472행이었다. 입력이 바뀌었다면 `source_versions`와 해당 월을 먼저 기록한다. 단독 검증 결과를 통합 검증 통과로 간주하지 않는다.

**2026-12-17 통합 생성 결과** — T01은 추정 0건을 제외한다. 아래 비율은 학습 기간 경계를 적용하기 전, 각 월의 피처 전체 행을 기준으로 한다. C 22열과 F 65열의 공통 입력 및 정답이 모두 일치했다. F의 N-D 34열도 별도 검증본과 전 행 일치했다. 대여와 반납의 유효 행 수는 같은 구간에서 같다.

| 월 | 조합당 행 수 | 0~30분 | 30~60분 | 60~120분 | 정답 6개 모두 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025.01 | 12,340,512 | 3.96% | 3.96% | 1.32% | 47,271행 (0.38%) |
| 2025.07 | 12,353,472 | 10.74% | 10.74% | 5.00% | 255,888행 (2.07%) |

기존 학습셋의 7월 8일 01:00~01:50 KST 16,266행에서 기온이 −50°C이고 나머지 실황 4개 열은 NULL이다. 해당 시각에 쓰는 00시 실황에서 32개 중 30개 격자의 강수량·습도·풍속이 비었고 강수형태도 2개 격자에만 있었다. 새 정책으로 7월 8일 하루의 기상 피처를 재생성해 해당 16,266행의 보완과 다른 382,038행의 값 일치를 확인했다. 학습 전 월별 C·F를 같은 정책으로 다시 생성한다. 7월 공휴일명 전체 결측은 등록된 공휴일이 없어 정상이다. 이 검사는 T02의 28일 경계 검증이나 모델 성능 평가를 포함하지 않는다.

**Q04.** [재고 채점 코드](src/ai_backend/training/model_c_metrics.py)는 실행별 집계 결과를 만든다. 아래 공통 키 파일 저장과 다른 정답 기준의 고정 실측 재채점은 별도 분석 작업이다. 키가 다르면 화면에 표시된 두 MAE로 순위를 정하지 않는다.

- 검증 월별로 C의 피처 키를 기준으로 삼는다. 정각 재고는 시작과 종료 모두 유효한 키를 저장한다. 월말 다음 달 00시·01시는 검증 기간 안에 있을 때만 사용한다. [과거 순유입 조회](src/ai_backend/training/inventory_benchmarks.py)에서 B02가 있는 부분집합을 구분한다.
- 거래 키는 T01 기반으로 여섯 타깃의 유효 여부를 각각 표시한다. 방향별로 첫 두 구간이 모두 실측이면 60분, 세 구간 모두 실측이면 120분 누적량을 평가한다. 대여·반납이 모두 기록된 시간만으로 재고 평가를 제한하지 않는다.
- 권장 보관 경로는 로컬 `<작업 폴더>/evaluation/<평가셋 ID>/YYYY-MM/`다. `keys.parquet`에 두 키와 `inventory_60`, `inventory_120`, `inventory_common_60`, `inventory_common_120`, 여섯 타깃별 유효 여부를 둔다. `manifest.json`에 정렬 순서·월별 건수·키 중복 수·입력 ID·분할 경계·SHA-256을 저장한다. 키를 같은 순서로 정렬해 비교하고, 파일 해시는 보존한 파일의 동일성 확인에 쓴다.
- 저이용·고이용 대여소의 구분 기준과 출퇴근 시간 구간을 검증 결과를 보기 전에 기록한다. 조건을 바꾸면 새 평가셋 ID를 발급한다. 채점에 실패한 행은 예측률과 사유에 남긴다.

## 2. 규칙 기반 비교 기준

Q 통과 후 검증 6개월에 동일한 재고 환산 규칙을 적용한다. B01·B02는 일반 학습에서 재고와 거래 폴더를 지정하면 모델과 함께 채점된다. T01 실행으로 수치를 얻어도 된다. B02가 없는 전체 실측 키의 B01은 시작·종료 재고로 별도 집계한다.

- [ ] **B01 · 현재 재고 유지** — 시작 재고를 60분·120분 후 예측으로 복사한다. 표본의 절대오차가 실측 재고 변화량의 절댓값과 일치해야 한다.
- [ ] **B02 · 평소 순유입량 반영** — 적용 월 시작 직전 56일의 같은 대여소·요일·정각에서 1시간 순반납량(반납−대여)을 평균한다. 10분 6칸이 유효한 시간만 쓰며 운영·수집 근거가 있는 경우 확인된 빈 칸도 사용한다. 이력이 없으면 공통 비교에서 제외하고 제외율을 기록한다. 120분은 같은 대여소에서 연속으로 유효한 두 시간의 순반납량을 합한 뒤 과거 평균을 구한다. 60분 표본 수와 구분한다.
- [ ] **B03 · 선택** — 원안의 10분 칸별 평균과 B01 대체 방식은 별도 구현·검증한다. B02 결과와 구분한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| B01 |  |  |  |  |
| B02 |  |  |  |  |
| B03 |  |  |  | 선택 |

**결정 기록**　공통 키 B01 ______대 / B02 ______대　B02 이력 부족 제외율 ______%

## 3. 학습 정답 선택

초기 설정 L과 피처 C를 고정한다. T02 원본에 운영·수집 근거가 모두 있으면 T01-confirmed와, 그 외에는 T01-recorded와 비교한다. 0-2에서 정한 동일 입력과 학습·검증 월을 사용하고 두 실행의 피처 열과 값이 일치하는지 확인한다. 월별 기본 보고서는 정답 표본이 다르므로 이용량 비교에는 Q04의 고정 실측 키로 별도 채점한 수치만 사용한다. T02에서 추정 근거가 부족한 칸은 결측으로 유지한다.

- [ ] **T01 · 추정 제외** — 운영·수집 근거가 없으면 기록 기준(`recorded`), 두 근거가 모두 있으면 확인 기준(`confirmed`)으로 구분한다. 같은 실험의 12개월은 모두 같은 기준이어야 한다. 여섯 타깃별 유효 학습 건수를 기록한다.
- [ ] **T02 · 추정 0건 포함** — 세 구간의 Q02를 통과한 통합본에서만 옵션을 켜고 기존 실측 정답의 변경이 0건인지 확인한다. 추정값을 입력 피처로 사용하지 않는다. 저이용·고이용 대여소별 재고 오차도 비교한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| T01-recorded |  |  |  |  |
| T01-confirmed |  |  |  |  |
| T02 |  |  |  |  |

**결정 기록**　채택한 target_basis ______　선정 근거 ______　저이용 대여소 영향 ______

### LightGBM 학습 명령

T01의 구간 종료 경계와 Q03·Q04를 확인한 뒤, 0-3의 `$C`로 2025년 12개월을 모두 생성한 상태에서 실행한다. 아래는 T01용이며 T02는 세 구간의 28일 검사를 통과한 통합본에서만 `$caseId`를 변경한다. 0-3의 `$C` 배열을 그대로 유지한다. 모델 공유를 원하지 않으면 `MODUTA_DRIVE_ROOT`가 설정되지 않은 세션에서 실행한다.

```powershell
$caseId = 'T01'
$t01Basis = 'recorded'  # T01에서만 사용. 운영·수집 확인 기준이면 'confirmed'
if ($caseId -cnotin @('T01','T02')) { throw 'T01 또는 T02를 지정하세요.' }
if ($caseId -eq 'T01' -and $t01Basis -cnotin @('recorded','confirmed')) { throw 'T01 기준을 확인하세요.' }
$basisId = if ($caseId -eq 'T02') { 'estimated' } else { $t01Basis }
$experiment = if ($caseId -eq 'T02') { 'T02' } else { "T01-$t01Basis" }
$caseProfile = & $py -c "import sys; from ai_backend.features.dataset_catalog import feature_profile; print(feature_profile(tuple(sys.argv[2:]), include_estimated_zeros=sys.argv[1]=='T02'))" $caseId @C
if ($LASTEXITCODE -ne 0) { throw '조합명 확인 실패' }
if ($caseId -eq 'T02' -and -not $caseProfile.EndsWith('-estimated_zero_v2')) { throw '서울 v2 추정 경계 검사 필요' }
$policies = & $py -c "import json,sys; from ai_backend.training import build_targets as t; from ai_backend.features.profile_versions import WEATHER_POLICY, PRESSURE_FALLBACK; print(json.dumps(dict(target=getattr(t, sys.argv[1].upper()+'_TARGET_BASIS'), weather=WEATHER_POLICY, pressure=PRESSURE_FALLBACK)))" $basisId
if ($LASTEXITCODE -ne 0) { throw '정답 및 기상 기준 확인 실패' }
$expected = $policies | ConvertFrom-Json -ErrorAction Stop
$trainMonths = 1..6 | ForEach-Object { '2025-{0:D2}' -f $_ }
foreach ($i in 1..12) {
    $ym = '2025-{0:D2}' -f $i
    $dir = Join-Path (Join-Path $sets120 $caseProfile) $ym
    $m = Get-Content -LiteralPath (Join-Path $dir 'manifest.json') -Raw -Encoding utf8 -ErrorAction Stop | ConvertFrom-Json
    $q = Get-Content -LiteralPath (Join-Path $dir 'quality.json') -Raw -Encoding utf8 -ErrorAction Stop | ConvertFrom-Json
    if ($m.max_minutes -ne 120 -or @($m.target_columns).Count -ne 6 -or $m.target_columns -notcontains 'target_rental_60_120' -or $m.target_columns -notcontains 'target_return_60_120') { throw "$ym 120분 정답 6종 확인 필요" }
    if ($m.month -ne $ym -or $m.target_basis -cne $expected.target -or $m.dataset_id -ne $q.dataset_id -or $q.key_check -ne 'passed' -or $m.weather_fallback.policy -cne $expected.weather -or $m.pressure_release.fallback -cne $expected.pressure -or $m.usual_pf.basis -ne 'recorded_nonempty_pf_v1') {
        throw "$ym 입력 또는 정답 기준 확인 필요"
    }
}
$settings = Join-Path $work 'lightgbm-L.json'
'{"objective":"regression","learning_rate":0.05,"num_leaves":63,"max_depth":8,"min_data_in_leaf":100,"feature_fraction":0.8,"bagging_fraction":0.8,"bagging_freq":1,"seed":42}' | Set-Content -LiteralPath $settings -Encoding utf8
if ($env:MODUTA_DRIVE_ROOT) { throw '로컬 검증용 세션에서 MODUTA_DRIVE_ROOT 설정을 확인하세요.' }
& $py -m ai_backend.training.train_model_c --dataset-dir $sets120 --max-minutes 120 --models-dir $models --profile $caseProfile --train-months @trainMonths --validation-start 2025-07 --validation-end 2025-12 --algorithm lightgbm --rounds 120 --settings $settings --selection-metric mae --inventory-dir (Join-Path $bike 'inventory') --rental-dir (Join-Path $bike 'rental_10min') --run-title "서울-v1.4-120m-$experiment-C-2025"
if ($LASTEXITCODE -ne 0) { throw "$caseId 학습 실패" }
```

**중단 후 재개 확인** — 일반 학습은 같은 명령 끝에 `--resume`을 붙이거나 화면의 **이어서 학습**을 이용한다. 같은 PC·모델 저장 위치에서 데이터 버전, 피처, 기간, 최대 예측 시간, 알고리즘·설정과 공유 제한이 일치하는지 확인한다. 크기와 SHA-256이 맞는 완료 모델만 복원한다. 중단된 타깃은 첫 반복부터 학습한다. 최종 `manifest.json`의 `resumed_targets`와 모델 6개를 대조한다. 후보 탐색 도중의 모델은 이 방법으로 복원하지 않는다.

T02는 추정 0건 3구간 검증 후 위 코드 첫 줄의 `$caseId`를 `'T02'`로 변경해 실행한다. T02에서는 `$t01Basis`를 무시한다. T01에서 `$t01Basis`는 생성된 정답을 검사하는 용도다. 생성기가 근거 파일에 따라 결정한 기준을 바꾸지는 않는다. 두 기준을 비교할 때는 0-2의 T01 입력 분리 절차에 따라 입력 루트와 출력 폴더를 각각 분리한다.

### 결과 확인과 재시도

| 위치 | 확인할 내용 |
| --- | --- |
| `<작업 폴더>/models/run-*/manifest.json` | `run_id`, 실행자, `datasets`, `training_months`, `validation_months`, `feature_columns` 순서, `target_basis`, `max_minutes=120`, `prediction_intervals=[[0,30],[30,60],[60,120]]`, `training_rows`, `training_settings`와 `models`에 적힌 파일 6개 |
| 같은 폴더 `metrics.json` | 주 지표 `overall.inventory_60.mae`와 `samples`, 월별 `monthly`, 재고 누락·조회 오류 `inventory_notes` |
| `metrics.json` 확장 평가 | `overall.rental_0_120`·`return_0_120`·`inventory_120`의 MAE·RMSE·표본 수를 각각 확인한다 |
| `inventory_comparison.overall` | `candidate_samples`·`observed_samples`는 전체 범위, `samples`는 B02까지 가능한 공통 범위다. 공통 범위의 `model_c`·`persistence`·`historical`을 비교한다. 후보 집계가 중단된 월과 전체의 후보 수·확보율은 `null`이다. |
| `inventory_comparison_120.overall` | 동일한 항목을 120분 공통 표본에서 확인한다. 60분 결과와 표본 수를 합치지 않는다 |
| `selection_score` | `--selection-metric mae`일 때 여섯 이용량 타깃 MAE의 평균이다. 한 타깃이라도 표본이 없으면 종합 점수는 산출하지 않는다. 60분 재고 MAE와 구분한다 |
| 팀 공유 | 로컬 결과를 먼저 확인하고 공유 가능한 완성본만 게시한다. 공유 실행은 `bike-ai/models/horizon-120m-v2/<알고리즘>/run-*/`에서 찾는다. 팀원에게 Run ID·학습셋 ID와 결과 경로를 전달한다. 로컬 MLflow 링크만으로는 다른 PC에서 확인하기 어렵다 |

- 재고 표본이 0이면 `inventory_notes`와 `--inventory-dir`, 정각 키·대여소 번호, 해당 월 파일을 확인한다. 전체 실측은 있는데 공통 표본이 0이면 `--rental-dir`와 이전 56일의 완전한 시간 수를 확인한다.
- 입력 누락이나 해시 불일치가 발생하면 [입력 판정](src/ai_backend/features/monthly_inputs.py)과 기존 정제 기록을 먼저 대조한다. 기존 결과의 manifest를 수동 수정하지 않는다. 메모리·디스크 부족은 [저장 공간과 메모리 점검](README.md#메모리와-저장-모델-재검증)을 참고한다.

## 4. 알고리즘 4종 비교

T에서 채택한 기준과 예비 학습 6개월을 고정한다. 메모리가 부족하면 월·시간대·이용량 구간별로 공통 학습 표본을 추출하고 키를 저장한다. 모든 알고리즘에 같은 축소 조건을 적용한다. 검증 키는 유지한다.

- [ ] **M01 · LightGBM × C** — 22개 입력으로 6개 모델을 학습한다. 직전 거래 없이 예측되는지 확인한다.
- [ ] **M02 · LightGBM × D** — 31개 입력으로 6개 모델을 학습한다. C와 최근 이용량 추가 효과를 비교한다.
- [ ] **M03 · XGBoost × C** — 22개 입력으로 6개 모델을 학습한다. 직전 거래 없이 예측되는지 확인한다.
- [ ] **M04 · XGBoost × D** — 31개 입력으로 6개 모델을 학습한다. C와 최근 이용량 추가 효과를 비교한다.
- [ ] **M05 · CatBoost × C** — 22개 입력으로 6개 모델을 학습한다. 직전 거래 없이 예측되는지 확인한다.
- [ ] **M06 · CatBoost × D** — 31개 입력으로 6개 모델을 학습한다. C와 최근 이용량 추가 효과를 비교한다.
- [ ] **M07 · Random Forest × C** — 22개 입력으로 6개 모델을 학습한다. 직전 거래 없이 예측되는지 확인한다.
- [ ] **M08 · Random Forest × D** — 31개 입력으로 6개 모델을 학습한다. C와 최근 이용량 추가 효과를 비교한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| M01 |  |  |  |  |
| M02 |  |  |  |  |
| M03 |  |  |  |  |
| M04 |  |  |  |  |
| M05 |  |  |  |  |
| M06 |  |  |  |  |
| M07 |  |  |  |  |
| M08 |  |  |  |  |

**결정 기록**　C 1·2순위 ______　D 1·2순위 ______　같은 알고리즘의 C 대비 D 개선율 ______%　메모리·추론 제약 ______

## 5. 피처 조합 선택

D에서 1순위인 알고리즘으로 A~G4의 효과를 비교한다. 직전 거래를 운영 시점에 구할 수 없으면 C의 1순위로 A~C와 C0를 비교하고, D 이상은 연구 결과로 분리한다. 알고리즘·설정·학습 표본이 모두 같을 때만 M 결과를 재사용한다. 여러 열을 함께 추가한 효과는 그룹 단위로 해석한다.

- [ ] **F01 · A · 13개** — 기본 ML 성능을 B01·B02와 비교한다.
- [ ] **F02 · B · 20개** — A 대비 달력·거치대·평소 패턴 효과를 계산한다.
- [ ] **F03 · C · 22개** — B 대비 기압·고도 효과를 계산한다.
- [ ] **F04 · D · 31개** — C 대비 최근 이용량 효과와 결측률을 기록한다.
- [ ] **F05 · E1 · 41개** — D 대비 SD 효과와 이웃 관측률을 확인한다.
- [ ] **F06 · E2 · 41개** — D 대비 OD 효과와 이웃 관측률을 확인한다.
- [ ] **F07 · E3 · 45개** — D 대비 DC 효과와 이웃 관측률을 확인한다.
- [ ] **F08 · F · 65개** — D 및 가장 좋은 E 조합과 비교한다.
- [ ] **F09 · G1 · 67개** — 지하철 승하차의 추가 효과와 유효값 비율을 확인한다.
- [ ] **F10 · G2 · 66개** — 행사 수의 추가 효과를 보고하고 일정 공개 시점을 확인한다.
- [ ] **F11 · G3 · 68개** — 지하철과 행사를 함께 추가해 F·G1·G2와 비교한다.
- [ ] **F12 · G4 · 70개** — 검증 월 전체의 버스 입력을 확보할 때까지 보류한다.
- [ ] **F13 · 2순위 교차 확인** — 선정 조합과 동일 조건으로 해당 그룹 2순위 알고리즘을 실행한다.
- [ ] **F14 · C0 ↔ C** — P-F의 평소 대여·반납량 결측 감소가 실측 재고 MAE 개선으로 이어지는지 확인한다.
- [ ] **F15 · D0 ↔ D** — 직전 이용량의 기존 6열과 T4 9열을 비교한다. 거래가 드문 대여소의 예측률과 오차를 함께 기록한다.
- [ ] **F16 · F0 ↔ F** — 같은 T4 위에서 이웃 이용량 18열과 N-D 34열을 비교한다. 매핑 수와 참여 수를 포함한 묶음 단위 효과로 해석한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| F01 |  |  |  |  |
| F02 |  |  |  |  |
| F03 |  |  |  |  |
| F04 |  |  |  |  |
| F05 |  |  |  |  |
| F06 |  |  |  |  |
| F07 |  |  |  |  |
| F08 |  |  |  |  |
| F09 |  |  |  |  |
| F10 |  |  |  |  |
| F11 |  |  |  |  |
| F12 |  |  |  | 버스 자료 보류 |
| F13 |  |  |  |  |
| F14 |  |  |  |  |
| F15 |  |  |  |  |
| F16 |  |  |  |  |

**결정 기록**　선정 조합 ______　알고리즘 ______　운영 가능한 대체 조합 ______　선정 근거 ______

## 6. 학습 기간 비교

학습 종료 월을 2025.06으로 맞춘다. 기간 외 조건은 고정하고 각 기간의 유효 학습 행 전체를 사용한다. 월별 오차·통합 오차·학습 시간과 함께 초기 이력이 짧은 월의 피처 결측률을 기록한다.

- [ ] **P01 · 2024.07~2025.06 · 12개월** — 최근 사계절만 사용한다.
- [ ] **P02 · 2023.07~2025.06 · 24개월** — 최근 두 해의 효과를 비교한다.
- [ ] **P03 · 2023.01~2025.06 · 30개월** — 2022년을 선행 이력으로 둔 기본안이다.
- [ ] **P04 · 선택 · 2022.02~2025.06 · 41개월** — 2022.01은 선행 이력이 없고 DC 이웃은 3월부터 확인된다. 선택 피처의 생성 가능 월·결측률을 점검하고 조건이 맞을 때만 실행한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| P01 |  |  |  |  |
| P02 |  |  |  |  |
| P03 |  |  |  |  |
| P04 |  |  |  | 선택 |

**결정 기록**　학습 기간 ______　P03 대비 차이 ______　변경 사유 ______

## Optuna 탐색 범위 제안

| 알고리즘 | 탐색 항목 |
| --- | --- |
| GBDT 공통 | 반복 120~800, learning_rate 0.01~0.15 |
| LightGBM | num_leaves 15~127, max_depth 7~12, min_data_in_leaf 20~500, feature_fraction 0.6~1.0, bagging_fraction 0.6~0.99, bagging_freq=1 고정 |
| XGBoost | max_depth 4~12, min_child_weight 1~30, subsample·colsample_bytree 0.6~1.0, reg_lambda 0.01~20 |
| CatBoost | depth 4~10, l2_leaf_reg 1~20, random_strength 0~5 |
| Random Forest | 트리 100~300, max_depth 8~24, min_samples_leaf 10~100, max_features 0.4~1.0, max_samples 0.3~0.8 |

LightGBM은 위 범위에서 num_leaves ≤ 2^max_depth를 만족한다. Random Forest는 bootstrap=True로 고정한다. 탐색 범위는 제안값이다. 실제 전달한 고정값·범위·손실·시드·시도 횟수와 Study ID를 저장한다.

## 7. 튜닝 및 최종 설정 확정

현재 Optuna 실행은 재고 평가를 생략한다. 동일 학습 표본과 동일 검증 월에서 여섯 타깃 MAE의 산술평균으로 알고리즘별 후보를 3개씩 추린다. 각 후보를 일반 학습으로 다시 실행하고 Q04의 동일 실측 재고 키에서 60분 재고 MAE로 최종 순위를 정한다. Trial 1회당 회귀 모델 6개를 학습한다. 탐색 20~30회면 후보 재학습 전에 120~180개를 학습하는 셈이다.

- [ ] **H01 · 1순위 탐색** — 10~15회 탐색하고 초기값 대비 검증 개선율과 최적 Trial ID를 남긴다.
- [ ] **H02 · 2순위 탐색** — 같은 표본과 탐색 횟수를 적용한다. 초기값 대비 개선율과 최적 Trial ID를 남긴다.
- [ ] **H03 · 선택 · 추가 탐색** — 연산 여유가 있으면 우세한 후보를 20~30회 추가 탐색한다. 손실함수 변경 효과는 다른 조건을 고정하고 비교한다.
- [ ] **H04 · 전체 학습 자료 재검증** — 선정 기간의 전체 유효 학습 행으로 최종 후보를 다시 학습한다. 검증 6개월에서 두 규칙 모델과 비교하고 최종 설정·모델·평가 코드를 고정한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| H01 |  |  |  |  |
| H02 |  |  |  |  |
| H03 |  |  |  |  |
| H04 |  |  |  |  |

**결정 기록**　모델 Run ID ______　피처 ______　기간 ______　파라미터 링크 ______　검토자 ______

## 8. 2026년 독립 테스트

H04 완료 후에만 성능을 확인한다. 2025년 하반기는 검증용으로 유지한다. 테스트 결과를 보고 설정을 바꾸면 같은 기간의 재평가를 독립 테스트로 보고하지 않는다. 2026년 1~6월 대여 이력 원본은 있으나 현재 확인한 서울 정제 경로에는 해당 기간의 10분 실적과 정각 재고 월별 파일이 없다. 원본 수록 월과 평가 가능 월을 구분한다.

- [ ] **S01 · 테스트 준비** — 2026년 원본·기상·재고·기준판·이웃 자료의 실제 가용 월을 확인한다. 월별 누락과 제외 사유를 기록하고 평가 키를 고정한다.
- [ ] **S02 · 최종 성능 산출** — 고정된 모델과 B01·B02를 같은 키에서 평가한다. 검증과 테스트 수치를 분리하고 두 기준 대비 개선율을 각각 기록한다.
- [ ] **S03 · 결과 인계** — 모델 6개, 입력 열 순서·자료형, 전처리 버전, 월별 결과, 실행 로그를 공유한다. 다른 환경에서 동일 입력에 대한 예측을 대조한다.

| ID | Run ID 또는 링크 | 재고 MAE / RMSE | 공통 N / 예측률 | 판정·비고 |
| --- | --- | --- | --- | --- |
| S01 |  |  |  |  |
| S02 |  |  |  |  |
| S03 |  |  |  |  |

**결정 기록**　테스트 기간 ______　B01 대비 ______%　B02 대비 ______%　최종 인계 링크 ______

## 담당자 교체 시 인계할 내용

- [ ] 동일한 코드 커밋·`uv.lock`과 실험 문서 버전, 실행자 ID, 케이스별 상태, 다음 실행 명령을 남긴다. 인증 키와 개인 PC의 절대 경로는 공유하지 않는다.
- [ ] 월별 `dataset_id`·`source_versions`·`target_basis` 및 Q04 평가셋 ID와 키 해시를 남긴다. 모델 6개와 두 JSON, 실행 로그, 채택 근거와 제외한 후보를 연결한다.
- [ ] 다음 담당자는 저장 모델을 다시 읽어 같은 입력의 여섯 예측값과 재고 환산을 대조한다. 2026년 평가를 이미 열람했다면 기간·시점·모델 버전을 명시한다.
- [ ] 아래 양식을 케이스별로 복제한다. 다음 담당자에게 마지막 성공 단계와 재시도 범위, 미해결 문제를 전달한다.

## 실행 기록 양식 | 필요할 때 복제

### 케이스 ID ______ · 실행일 ______ · 담당자 ______

- 목적 및 비교 대상 ID ______
- Run ID / MLflow 링크 ______
- 문서 버전 / 코드 커밋 / 월별 학습셋 ID / 평가 키 버전 ______
- 피처 ID 목록 / P-F·T4·N-D·날씨 정책 / 결측률·보완 건수 링크 ______
- 학습·검증·테스트 월 ______
- 알고리즘 / 피처 코드 / 실제 열 수 / 정답 기준 ______
- 파라미터 파일 / 시드 / 표본 추출 방식 / 결측 처리 ______
- 타깃별 학습 건수(첫 구간 대여·반납, 둘째 구간 대여·반납 순) ______
- 최대 예측 시간 / 정답 기준 버전 / 추정 포함 전후 유효 건수 / 기간 경계로 제외한 건수 / 복원한 타깃 ______
- 정각 후보 N / 양쪽 실측 N / 세 방법 공통 N / 이력 부족 제외율 ______
- 실측 키 해시 / 비교 키 해시 / 거래 타깃별 실측 키 해시 ______
- 학습 시간 / 최대 메모리 / 전체 대여소 추론 시간 / 모델 용량 ______

| 평가 대상 | MAE | RMSE | 실측 N | 비고 |
| --- | --- | --- | --- | --- |
| 0~30분 대여 |  |  |  |  |
| 0~30분 반납 |  |  |  |  |
| 30~60분 대여 |  |  |  |  |
| 30~60분 반납 |  |  |  |  |
| 60~120분 대여 |  |  |  |  |
| 60~120분 반납 |  |  |  |  |
| 0~60분 누적 대여 |  |  |  |  |
| 0~60분 누적 반납 |  |  |  |  |
| 0~120분 누적 대여 |  |  |  |  |
| 0~120분 누적 반납 |  |  |  |  |
| 30분 재고 |  |  |  | 실측 확보 시 |
| 60분 재고 전체 실측 |  |  |  | 주 지표 |
| 60분 재고 세 방법 공통 |  |  |  | B01·B02 대비 개선율 |
| 120분 재고 전체 실측 |  |  |  | 보조 지표 |
| 120분 재고 세 방법 공통 |  |  |  | B01·B02 대비 개선율 |

±1대·±2대 적중률은 서울 추가 지표다. 서울 통합본에서 `within_1_pct`·`within_2_pct`를 확인한다. 과거 실행에 없으면 미산출로 표시한다. 아래 표는 60분과 120분 각각 기록한다.

| 공통 키 | 편향(대) | ±1대 이내(%) | ±2대 이내(%) | N |
| --- | --- | --- | --- | --- |
| B01 |  |  |  |  |
| B02 |  |  |  |  |
| 모델 C |  |  |  |  |

| 검증 월 | 60분 재고 MAE | RMSE | 공통 N | 예측률 | 120분 재고 MAE | 120분 N |
| --- | --- | --- | --- | --- | --- | --- |
| 2025.07 |  |  |  |  |  |  |
| 2025.08 |  |  |  |  |  |  |
| 2025.09 |  |  |  |  |  |  |
| 2025.10 |  |  |  |  |  |  |
| 2025.11 |  |  |  |  |  |  |
| 2025.12 |  |  |  |  |  |  |

- 전체 실측 재고 기준 월별 결과와 세 방법 공통 표본 결과를 별도로 첨부한다.
- 출퇴근·저이용·고이용 대여소별 결과 ______
- 실제 결과와 해석 ______
- 판정 / 채택 여부 / 근거 ______
- 문제 발생 시 재현 조건·로그·조치·재실행 ID ______
- 다음 작업 / 담당자 / 기한 ______
