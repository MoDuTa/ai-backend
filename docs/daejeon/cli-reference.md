# 선택 부록 · 대전 학습의 로컬 재현 명령

PowerShell 7에서 [대전 실행 버전](README.md) 프로젝트 루트를 열고 아래 블록을 순서대로 실행합니다. 정제된 공유 입력은 읽기만 하고, 실행마다 별도 로컬 경로를 사용합니다.

### 0-1. 환경과 경로

```powershell
$ErrorActionPreference = 'Stop'
git status -sb
git log -1 --oneline
uv sync --locked --python 3.13
if ($LASTEXITCODE -ne 0) { throw '환경 설치 실패' }
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$drive = (Resolve-Path -LiteralPath (Read-Host '공유 bike-ai 폴더')).Path
$dj = Join-Path $drive 'regions/daejeon'
if (-not (Test-Path -LiteralPath $dj)) { throw '대전 지역 폴더를 찾을 수 없습니다' }
$work = Join-Path $PWD ('data/daejeon-practice/' + [guid]::NewGuid().ToString('N'))
$sets = Join-Path $work 'training_sets'
$sets120 = Join-Path $sets 'horizon-120m-v2'
$models = Join-Path $work 'models'
New-Item -ItemType Directory -Path $work | Out-Null
Write-Output $work
```

#### 대전 통합본 확인

```powershell
& $py -m ai_backend.features.build_monthly_dataset --help
& $py -m ai_backend.training.train_model_c --help
```

생성 명령에 `--target-policy`와 `--max-minutes`, 학습 명령에 `--region`과 `--max-minutes`가 있는지 봅니다. PR #46의 공통 구간 지원과 PR #53의 대전 정책 지원이 모두 필요합니다.

### 0-2. 입력이 없을 때 찾을 위치

#### 대전 원천과 정제본 확인

```powershell
$months = @('2025-06', '2025-07')
$required = @(
    'processed/bike/station_basics/monthly/monthly.parquet'
    'processed/bike/station_identity_v1/station_identity.parquet'
    'processed/bike/station_elevation/srtm/station_elevation.parquet'
    'processed/weather/observation_hourly_filled_v1/2025.parquet'
    'processed/weather/sea_level_pressure_hourly/2025.parquet'
)
foreach ($ym in $months) {
    $required += "processed/bike/rental_10min/$ym.parquet"
    $required += "processed/bike/features/rental_profile_b_v2/$ym.parquet"
    $required += "processed/bike/targets/model_c_recorded_v1/$ym/targets.parquet"
}
foreach ($relative in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $dj $relative))) { throw "누락 $relative" }
}
if (-not (Test-Path -LiteralPath (Join-Path $drive 'raw/calendar/holiday/2025.json'))) {
    throw '공통 공휴일 파일 누락'
}
```

#### 정답 정책과 보정본 확인

위 검사는 주요 파일의 존재만 확인합니다. 전후 월 실적·정제 명세·보정본과 체크섬은 생성 시 추가 확인합니다. [입력 목록](01-data-catalog.md)에서 해당하는 경로를 확인하세요. 대전 C는 `--target-policy C`를 사용합니다. 서울의 `--include-estimated-zeros`나 서울 전용 재고 경로를 넘기지 않습니다.

### 0-3. 대전 통합본으로 2025년 6월·7월 M0 생성

```powershell
$groups = 'month season weekend holidays weather precipitation pressure srtm_elevation profile_avg commute profile_windows profile_quality'.Split(' ')
$profile = 'features-dj3-mo-se-we-el-cm-ho-wx-pt-pr-pa-pw-pq-id_v1-daejeon_c_v1'
$regionDir = Join-Path $sets120 'regions/daejeon'
foreach ($ym in $months) {
    $dest = Join-Path $regionDir "$profile/$ym"
    if (Test-Path -LiteralPath $dest) { throw "이미 존재하는 결과 $dest" }
    $options = @('--drive-root', $drive, '--output-dir', $sets,
                 '--region', 'daejeon', '--max-minutes', '120',
                 '--month', $ym, '--target-policy', 'C', '--features') + $groups
    & $py -m ai_backend.features.build_monthly_dataset @options
    if ($LASTEXITCODE -ne 0) { throw "$ym 생성 실패" }
    foreach ($file in 'manifest.json','quality.json','features.parquet','targets.parquet') {
        if (-not (Test-Path -LiteralPath (Join-Path $dest $file))) { throw "$ym 누락 $file" }
    }
    $info = Get-Content -LiteralPath (Join-Path $dest 'manifest.json') -Raw | ConvertFrom-Json
    if ($info.region -ne 'daejeon' -or $info.max_minutes -ne 120 -or $info.target_policy -ne 'C') {
        throw "$ym 지역 또는 정답 기준 확인 필요"
    }
    $info | Select-Object month,dataset_id,region,max_minutes,target_policy,target_basis,feature_rows
}
```

생성 명령에는 기본 출력 루트 `$sets`를 지정합니다. 학습 명령에는 예측 시간 경로를 포함한 `$sets120`을 지정합니다. [품질 검사](04-dataset.md)를 마친 뒤 학습하세요.

### LightGBM 학습 명령

아래 명령은 명시적 Drive 게시 옵션을 생략하고 실행 중에만 환경 변수의 공유 경로도 해제합니다. 중단 후에는 같은 `$work`와 학습 조건에서 `--resume`을 추가할 수 있습니다.

```powershell
$json = Join-Path $work 'lightgbm.json'
'{"objective":"regression_l1","seed":42,"num_threads":4}' | Set-Content -LiteralPath $json -Encoding utf8
$train = @('--dataset-dir', $sets120, '--region', 'daejeon', '--max-minutes', '120',
           '--models-dir', $models, '--profile', $profile, '--train-months', '2025-06',
           '--validation-start', '2025-07', '--validation-end', '2025-07',
           '--algorithm', 'lightgbm', '--rounds', '5', '--settings', $json,
           '--selection-metric', 'mae', '--run-title', '대전-실습-M0-정답C-120m-202506')
$previousDrive = $env:MODUTA_DRIVE_ROOT
try {
    $env:MODUTA_DRIVE_ROOT = $null
    & $py -m ai_backend.training.train_model_c @train
    if ($LASTEXITCODE -ne 0) { throw '대전 모델 학습 실패' }
} finally {
    $env:MODUTA_DRIVE_ROOT = $previousDrive
}
$run = Get-ChildItem -LiteralPath (Join-Path $models 'regions/daejeon') -Directory -Filter 'run-*' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $run) { throw '완료된 실행 없음' }
$files = @(Get-ChildItem -LiteralPath $run.FullName -File -Filter '*.txt')
if ($files.Count -ne 6) { throw '모델 파일 수 확인 필요' }
$metrics = Get-Content -LiteralPath (Join-Path $run.FullName 'metrics.json') -Raw | ConvertFrom-Json
$run.FullName
$files.Name
$metrics.overall.rental_0_120
$metrics.overall.return_0_120
```

마지막 출력에서 양방향 `samples`, `mae`, `rmse`를 [인계 기록지](08-experiments.md)에 옮깁니다. 기존 **기본 5열** 학습셋을 사용해 동작만 검사할 때는 해당 학습셋의 예측 시간별 루트와 조합명 `features-base-id_v1-daejeon_c_v1`을 사용하고 실행 제목에도 기본 5열이라고 표시하세요.

[이전](08-experiments.md) · [시작 안내](README.md) · [인계 요약](QUICKSTART.md)
