# 선택 부록 · 서울 학습의 로컬 재현 명령

웹에서 학습하는 팀원은 이 부록을 건너뛴다. 별도 사본에서 정답 기준이나 월 경계를 검사할 때만 저장소 루트에서 PowerShell 7로 사용한다. [웹 시작 안내](README.md)와 [실험 기록](../../seoul-training-tests.md)을 먼저 확인한다. 아래 경로는 웹과 독립적이다.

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

- [서울 인접 실황](../../src/ai_backend/features/seoul_weather.py), [P-F](../../src/ai_backend/preprocessing/rental_profile_pf.py), [T4](../../src/ai_backend/preprocessing/recent_usage_t4.py), [N-D](../../src/ai_backend/preprocessing/neighbor_usage_nd.py)가 없거나 다음 검사에서 ID가 누락되면 먼저 인계받은 코드 버전을 맞춘다.

```powershell
& $py -c "from ai_backend.features.registry import FEATURE_LABELS as f; from ai_backend.features.seoul_weather import WEATHER_POLICY; print(WEATHER_POLICY); print([f[k] for k in ('usual_pf','recent_t4','nd_sd','nd_od','nd_dc','pressure','srtm_elevation')])"
if ($LASTEXITCODE -ne 0) { throw '서울 피처 코드 또는 등록 설정 누락' }
& $py -m pytest -q tests/test_monthly_feature_selection.py tests/test_rental_status.py tests/test_inventory_benchmarks.py -k 'seoul_weather or pf_ or t4_ or nd_uses or split_guard or estimated_zero_guard or upgrade_retains or status_opt_in or inventory_baselines or pressure_hourly or srtm_optional'
if ($LASTEXITCODE -ne 0) { throw '관련 테스트 실패. 실패한 테스트와 로그를 기록하세요.' }
```

### 0-2. 입력이 없을 때 찾을 위치

경로는 `bike-ai/` 기준이다. `{월}`은 YYYY-MM, `{년}`은 YYYY다. 먼저 [월별 입력 판정](../../src/ai_backend/features/monthly_inputs.py)에서 해당 월의 파일과 의존 자료가 인정되는지 확인한다.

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
