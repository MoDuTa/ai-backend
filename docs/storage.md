# Google Drive와 PC Worker

[저장소 소개](../README.md) · [실행 명령](cli.md)

[저장 경로](storage-layout.md) · [학습 요청 서버](deployment.md#학습-요청-서버) · [지역별 학습 결과](#학습-결과의-지역별-저장-위치)

로컬 학습에서는 동기화 폴더를 사용합니다. 원격 요청을 받을 PC에서는 아래 API 연결과 대기열을 설정합니다.

## Google Drive API 연결 확인

동기화 앱이나 드라이브 문자 없이 공유 `bike-ai`의 폴더 목록과 지역별 카탈로그를 확인합니다. 기존 대시보드와 학습 파이프라인은 계속 로컬 경로인 `MODUTA_DRIVE_ROOT`를 사용합니다. 이 CLI는 웹 사용자 로그인이나 원격 학습을 시작하지 않습니다.

1. Google Cloud에서 Drive API를 활성화하고 [웹 애플리케이션용 OAuth 클라이언트](https://developers.google.com/identity/protocols/oauth2/web-server)를 만듭니다. 승인된 리디렉션 URI에 `http://127.0.0.1:8080/auth/google/callback`을 등록합니다. 외부 테스트 앱은 접속할 계정도 테스트 사용자로 등록합니다.
2. 프로젝트의 로컬 `.env`에 `MODUTA_GOOGLE_CLIENT_FILE`(저장소 밖에 내려받은 웹용 JSON의 절대 경로)과 `MODUTA_DRIVE_FOLDER_ID`(실제 `bike-ai` 폴더 주소에서 `/folders/` 뒤의 ID)를 입력합니다. 상위 폴더나 바로가기의 ID는 사용할 수 없습니다.
3. 로그인 동안 8080 포트를 비워 두고 아래 명령을 실행합니다. 브라우저에서 10분 이내에 동의하면 폴더 조회 성공 후 갱신 토큰을 저장합니다. 이후에는 `check`만 실행해도 됩니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive login
uv run --locked --env-file .env python -m ai_backend.drive check
uv run --locked --env-file .env python -m ai_backend.drive check --region seoul
uv run --locked --env-file .env python -m ai_backend.drive check --region daejeon
```

`--region`은 `regions/<지역>/config/catalog.json`을 다운로드해 기존 카탈로그 규칙으로 검사합니다. 파일이 없거나 경로에 동명이 여러 개이면 오류로 표시합니다. 연결 성공과 지역 카탈로그 유효성은 별도로 확인할 수 있습니다.

- Google의 [drive.readonly 권한](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)은 계정에서 읽을 수 있는 모든 Drive 파일에 적용됩니다. 필요한 자료에만 접근할 수 있는 계정 사용을 권장합니다. 이 명령은 지정한 루트와 그 아래만 조회하며 공유 파일을 수정하지 않습니다.
- 갱신 토큰은 Windows의 `%LOCALAPPDATA%\MoDuTa` 또는 다른 환경의 `~/.config/MoDuTa` 아래에 사용자별 파일로 보관합니다. OAuth JSON과 토큰 파일은 Git과 공유 Drive에 올리지 않습니다. [외부 테스트 상태](https://developers.google.com/identity/protocols/oauth2#expiration)에서는 Drive 갱신 토큰이 7일 후 만료되므로 다시 `login`합니다.
- 별도 서버에서 `check`를 실행할 때는 동일 클라이언트 JSON을 비밀 파일로 마운트하고 해당 앱의 `MODUTA_DRIVE_REFRESH_TOKEN`을 서버 비밀 환경변수로 주입합니다. 이 값이 설정되면 로컬 토큰보다 우선하며 새 로그인을 차단합니다.

## Drive 작업 요청과 진행 상태

공유 Drive에 학습 요청과 상태 기록을 저장합니다. 웹과 CLI에서 등록한 요청은 실행 PC의 Worker가 처리할 때까지 대기합니다. `worker_id`는 실행할 PC, `operator_id`는 요청자를 표시합니다. 두 값은 인증 수단으로 사용할 수 없습니다.

1. 앞 절의 OAuth 설정과 `bike-ai` 편집 권한이 필요합니다. `login --jobs`에서 읽기와 [앱 파일 관리 권한](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)을 함께 허용합니다. 기존 조회 토큰과 별도로 저장합니다. 서버에서만 `MODUTA_DRIVE_JOBS_REFRESH_TOKEN`을 비밀 환경변수로 지정할 수 있습니다.
2. `check --jobs`는 루트 권한을 검사합니다. **웹·CLI에서 요청을 받기 전에 관리자 한 명이** 아래 `jobs init`을 PC ID별로 한 번씩 순서대로 실행합니다. `desktop`은 실제 `MODUTA_WORKER_IDS`에 등록한 ID로 바꿉니다. 기존 폴더는 재사용하며 등록 시에는 공용 폴더를 생성하지 않습니다. `probe`는 연결 확인용 요청과 진행·완료 기록을 남깁니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive login --jobs
uv run --locked --env-file .env python -m ai_backend.drive check --jobs
uv run --locked --env-file .env python -m ai_backend.drive.jobs init --worker desktop
uv run --locked --env-file .env python -m ai_backend.drive.jobs init --worker drive-check
uv run --locked --env-file .env python -m ai_backend.drive.jobs probe --worker drive-check --operator tester
```

서울 학습 요청 예시입니다. 실행 PC ID는 영문 소문자·숫자로 시작하며 밑줄과 하이픈을 포함해 최대 63자입니다. 요청자는 `--operator` 또는 `MODUTA_OPERATOR_ID`로 지정합니다. 제목은 앞뒤 공백을 제외한 80자 이내이며 탭과 줄바꿈 등 제어 문자는 허용하지 않습니다. 학습 월은 건너뛸 수 있고 검증 월은 마지막 학습 월 이후의 연속된 달을 지정합니다. CLI는 등록 시 파일 존재 여부를 확인하지 않습니다. 과거 요청은 계속 조회할 수 있으며 새 기준에 맞지 않는 대기 요청은 Worker가 해당 건만 실패로 기록합니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive.jobs submit --worker desktop --operator tester --algorithm catboost --profile features-holidays-weather-precipitation-wx2 --train 2024-01 2024-02 --validate 2024-03 --title "서울 수요 예측"
uv run --locked --env-file .env python -m ai_backend.drive.jobs list --worker desktop
$job = Read-Host '등록할 때 출력된 job-으로 시작하는 ID'
uv run --locked --env-file .env python -m ai_backend.drive.jobs show --worker desktop --job $job
```

- `bike-ai/jobs/<worker_id>/<job_id>/request.json`이 있으면 대기(`queued`, 차수 0)로 봅니다. 진행 상태는 `status-000001.json`부터 새 파일로 추가합니다. 시간은 UTC입니다. 진행률은 줄일 수 없으며 자주 쓰는 대신 단계가 바뀔 때 기록하는 것을 권장합니다. 메시지와 제목은 공유되므로 인증 정보나 로컬 경로를 넣지 마세요.
- `--revision`에는 조회한 현재 차수를 입력합니다. 진행 중(`running`)은 0~99%, 성공(`succeeded`)은 100%와 실제 모델의 `--run-id`가 필요합니다. 실패(`failed`)와 취소(`cancelled`)는 마지막 진행률을 기록합니다. 종료 후에는 변경할 수 없습니다.
- [미리 발급한 Drive ID](https://developers.google.com/workspace/drive/api/guides/create-file)를 같은 차수에서 재사용해 중복 쓰기를 차단합니다. 시작 기록에 성공한 Worker만 학습을 실행해야 합니다. 충돌이나 통신 오류가 발생하면 먼저 `show`로 재조회하세요. 요청이 게시되지 않은 경우에만 같은 PC와 같은 `--job` ID로 등록을 재시도하세요.
- 새 작업은 예약한 ID로 폴더를 만들고 폴더 속성에 첫 요청 파일 ID를 보관합니다. 기존 형식의 요청도 조회·갱신할 수 있습니다. 웹·CLI·Worker를 함께 업데이트하세요.
- 같은 OAuth 앱이 생성한 동명 폴더가 여러 개면 내용이 있는 한 곳을 우선하며 모두 빈 경우에는 ID순으로 한 곳을 선택합니다. 여러 폴더에 내용이 있으면 기록 보존을 위해 중단합니다. 이 경우 관리자가 기존 기록과 PC 동기화 경로를 확인해야 합니다. 폴더를 임의로 삭제하거나 요청 파일을 옮기지 마세요.

- 60분 요청과 로컬 처리 기록은 예측 시간 필드를 생략해 기존 v1 형식을 유지합니다. 30·120분 요청은 작업 폴더에 `modutaJobs=3`을 표시하고 로컬에서는 `.worker-horizon-<키>.json`에 기록합니다. 구버전은 해당 요청을 건너뜁니다. 롤백 전에는 신규 접수를 중지하고 현재 버전에서 진행 중인 작업을 정리하세요. 확장 작업을 인수하려면 같은 PC와 Worker ID, 모델 경로에서 해당 버전을 다시 실행합니다. 이전 개발 버전이 v1 폴더에 예측 시간을 명시해 게시한 요청은 자동 변환하지 않으므로 해당 PC는 신버전을 유지합니다.

## 추정 0건 v2 원격 작업 배포 순서

웹은 대상 PC의 Worker 버전을 자동으로 확인하지 않습니다. 60분 요청도 추정 0건 v2 학습셋을 선택하면 구버전 Worker에서 실패할 수 있습니다.

1. 웹·CLI에서 새 요청 접수를 잠시 멈추고 기존 대기·실행 건을 처리한 뒤 Worker를 종료합니다.
2. 대상 PC마다 v2를 지원하는 동일한 배포 커밋으로 업데이트합니다. 아래 명령으로 의존성을 맞추고 기존 PC ID와 설정을 유지해 `--check` 후 Worker를 재시작합니다. 이 검사는 연결과 대기 건수만 확인합니다.
3. 웹과 요청 CLI도 같은 버전으로 업데이트합니다. 소규모 60분 v2 요청을 한 건 보내서 Worker의 학습과 결과 게시까지 확인한 뒤 전체 접수를 재개합니다. 업데이트하지 못한 PC에는 v2 요청을 보내지 않습니다.
4. 구버전 Worker에서 이미 실패로 끝난 요청은 업데이트 후 새 작업 ID로 등록합니다. 웹 접수 시 월별 `manifest.json`을 읽지 못하면 ID 예약 전에 중단됩니다. 이 경우 Drive 권한과 동기화 상태를 확인하고 명세를 다시 읽을 수 있을 때 접수합니다.

## PC Worker 실행

실행 PC에서 Worker를 켜면 웹과 CLI에서 등록한 학습 요청을 확인합니다. 요청과 상태는 Drive API로 처리하고 학습셋과 모델은 데스크톱용 Google Drive의 동기화 폴더를 사용합니다. 학습 중 요청 웹을 닫아도 Worker는 계속 실행됩니다.

1. **실행 PC**의 `.env`에 고유한 `MODUTA_WORKER_ID`를 하나 지정합니다. 예를 들어 데스크톱은 `desktop`, 노트북은 `laptop`으로 정하고 **서버**의 `MODUTA_WORKER_IDS`에 같은 이름을 등록합니다.
2. `MODUTA_DRIVE_ROOT`에는 그 PC에서 동기화한 `bike-ai` 경로를, `MODUTA_DRIVE_FOLDER_ID`에는 동일 폴더의 ID를 지정합니다. 동일한 Google OAuth 앱의 웹용 JSON을 `MODUTA_GOOGLE_CLIENT_FILE`로 지정하고 각 PC에서 `login --jobs`를 실행합니다. 인증 토큰과 MLflow DB는 PC별로 보관합니다. 웹 로그인은 Drive에 직접 쓰는 요청이나 CLI를 통제하지 않으므로 작업 폴더 쓰기 권한은 신뢰하는 팀원에게만 부여합니다.
3. 웹 전용 가상환경을 지정하지 않은 새 터미널에서 전체 학습 환경을 설치합니다. 아래 실행 방식 중 하나를 선택합니다.

```powershell
uv sync --locked --python 3.13
# 연결과 대기 건수만 확인
uv run --locked --env-file .env python -m ai_backend.drive.worker --check
# 최대 한 건 처리 후 종료
uv run --locked --env-file .env python -m ai_backend.drive.worker --once
# 30초 간격으로 계속 감시하고 요청 파일 동기화는 기본 10분까지 대기
uv run --locked --env-file .env python -m ai_backend.drive.worker --poll-seconds 30 --request-sync-timeout 600
```

- **시작** 시 이 PC의 가장 오래된 대기 요청부터 처리합니다. 연결 확인용 요청은 제외합니다. 동기화된 `request.json`과 API 요청이 일치하고, 로컬 학습 잠금과 Drive 시작 기록을 확보한 PC만 실행합니다. Worker가 처리할 요청을 CLI로 미리 실행 중으로 바꾸지 마세요.
- **요청 동기화**는 Worker가 대기열 첫 요청의 `request.json` 누락을 처음 확인한 시점부터 계산합니다. `--request-sync-timeout`은 초 단위이며 기본값은 600, 최솟값은 1입니다. 모델 폴더의 `.request-wait-*.json`에 요청 ID와 대기 시작 시각을 기록해 재시작 후에도 경과 시간을 유지합니다. 만료 시 파일이 도착했으면 정상 실행합니다. 여전히 없으면 해당 요청만 진행률 0%로 실패 사유를 기록하고 연속 실행에서는 다음 요청을 확인합니다.
- **Drive 연결 확인**이 필요하면 자동 실패를 보류합니다. `training_sets/`가 보이지 않거나, 해당 작업 폴더가 없고 뒤에도 API와 일치하는 요청 파일이 하나도 없는 경우입니다. 이때는 PC의 Drive 동기화 상태와 경로를 확인하세요. `--once`는 요청 대기 중에 한 번 조회하고 종료하므로 무인 운영에는 연속 실행을 사용합니다.
- **학습** 시 실행 시점의 Drive 체크섬을 실제 입력과 대조합니다. 선택한 구간의 전체 모델과 지표는 `data/models/model_c/<run_id>/`에, 실험은 로컬 MLflow에 기록합니다. 진행률은 주요 단계별로 표시됩니다.
- **공유 모델 경로**는 60분이면 `bike-ai/models/`, 30분이면 `bike-ai/models/horizon-30m/`, 120분이면 `bike-ai/models/horizon-120m-v2/`입니다. 각 경로 아래 `<알고리즘>/<run_id>/`에 모델을, `evaluations/<모델 식별자>/`에 재검증과 독립 테스트 결과를 저장합니다. 구버전에서 확장 모델을 부분 평가하지 않도록 기본 폴더에 복사하지 마세요. 기존 개발용 경로에 게시된 확장 모델은 원본 실행 폴더에서 새 버전으로 다시 게시하세요.
- **게시 확인**은 모든 예측 시간에 적용됩니다. Drive API에서 `run.json`, `artifacts/`의 전체 모델, `manifest.json`, `metrics.json`의 SHA-256이 모두 일치해야 완료 처리합니다. 99%에 머물면 PC의 Drive 동기화를 확인하세요.
- **복구** 시 같은 PC·ID·모델 경로를 사용합니다. `--once`에서 학습 결과의 동기화 확인이 기본 180초를 넘기면 종료 코드 2를 반환합니다. `--sync-timeout`으로 조정할 수 있습니다. 모델 폴더 아래 `.worker-*.json`은 진행 중인 작업의 로컬 기록입니다. 재시작 시 완성된 모델은 재학습 없이 게시를 이어가고 저장 전에 중단된 학습은 실패로 정리합니다. 실패한 학습은 새 요청으로 등록합니다.

## 학습 결과의 지역별 저장 위치

[지역별 경로 코드](../src/ai_backend/features/regions.py)는 서울의 기존 위치를 유지합니다. 로컬에서는 용도별로 지정한 폴더 아래에 대전 폴더를 두고, 공유 Drive에서는 `bike-ai/regions/daejeon/` 아래에 용도별 폴더를 둡니다.

| 산출물 | 로컬 기본 루트 | 서울 Drive 경로 | 대전 Drive 경로 |
| --- | --- | --- | --- |
| 월별 학습셋 | `data/training_sets/` | `training_sets/` | `regions/daejeon/training_sets/` |
| 모델 | `data/models/model_c/` | `models/<알고리즘>/` | `regions/daejeon/models/<알고리즘>/` |
| 검증 결과 | 모델 루트 아래 `evaluations/<모델 식별자>/` | `models/evaluations/` | `regions/daejeon/models/evaluations/` |
| Optuna | `data/optuna/` | `tuning_studies/` | `regions/daejeon/tuning_studies/` |

예를 들어 대전 로컬 모델 경로는 `data/models/model_c/regions/daejeon/run-*/`입니다. Optuna의 SQLite는 로컬에 두고 완료한 Study만 Drive에 공유합니다. 공유할 지역은 모델·검증의 manifest와 Study의 지역 정보로 결정합니다. 지역 항목이 없는 기존 서울 기록은 그대로 읽습니다. 모델과 검증 결과를 다른 지역으로 복사해도 해당 지역의 목록에 표시되지 않습니다.

## 전국 자전거 원본의 지역별 이동

공유 Drive의 `bike-ai` 경로를 `$drive`에 지정합니다. 첫 명령은 이동할 파일 수와 경로, 수집 목록 변경 행 수를 보여줍니다. 두 번째 명령은 대전 원본을 `regions/daejeon/raw/bike/` 아래로 옮기고 `metadata/collection_manifest.csv`를 갱신합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon --apply
```

전국 API에 저장된 지역을 한꺼번에 처리하려면 `--region daejeon`을 `--all`로 바꿉니다. 이 범위에는 `raw/bike/nationwide/`의 지자체별 일별 이용량과 대여소 스냅샷이 들어갑니다. 이동이 중단되면 같은 `--apply` 명령으로 이어갑니다. 이동 기록과 수집 목록의 백업은 Drive의 `metadata/`에 저장됩니다.

이동 전에 등록한 서울 사용자 피처는 기존 ID로 계속 사용합니다. 기존 위치에 파일이 없으면 새 지역 경로를 읽습니다. 이미 만든 학습셋도 이동한 입력의 체크섬이 기존 기록과 일치하면 워크플로우에서 재사용할 수 있습니다.

## 지역별 보유 데이터와 피처 목록 공유

각 PC에서 같은 버전의 플랫폼을 받은 뒤 **데이터 목록 및 생성 → 목록 새로고침**을 누르면 `bike-ai/regions/<지역>/config/catalog.json`을 다시 읽습니다. 서울과 대전은 각 지역의 기본 목록에 공유 설정을 적용합니다. 파일이 있는 자료는 한글 이름으로 묶이고 **지역별 피처 묶음**에서 입력 표와 출력 열을 확인할 수 있습니다.

- `sources`의 각 ID에 한글 `name`, 한 행의 `description`, `kind`(원본·정제), Drive 상대 경로 패턴 목록 `patterns`를 지정합니다. 기존 ID의 이름을 바꿔도 그 ID를 참조하는 묶음은 유지됩니다.
- `groups`의 각 ID에 한글 `label`, 입력 표 ID 목록 `sources`, 출력 열 목록 `columns`를 지정합니다. 목록은 모든 지역에서 볼 수 있습니다. 내장 피처와 입출력이 일치하면 서울 생성 화면의 표시 이름도 바뀝니다. 새 수치 표를 월별 생성에 결합하려면 **사용자 피처 만들기**에서 키·이용 가능 시각·열을 지정하세요. 해당 실행 정의는 같은 지역의 `config/custom_features/`에 저장됩니다. 대전 월별 모델 학습은 기존 지원 범위를 따릅니다.
- 기존 팀 설정을 유지하면서 최초 파일을 만들려면 아래 명령을 사용합니다. 다른 지역에는 그 지역의 자료 등록 TOML을 지정합니다. 생성 이후에는 공유 JSON을 편집하며, 월별 학습셋 manifest에 생성 시점의 카탈로그 SHA-256이 기록됩니다.

```powershell
uv run --locked python -m ai_backend.features.drive_catalog --drive-root "$drive" --region seoul --source-config "src/ai_backend/config/datasets.toml"
```

**국내 DEM 공유 범위**는 `dem.name`과 `dem.description`입니다. 국내 DEM 원본과 파생 자료는 공유하지 않습니다. NASA SRTM은 지역별 등록 경로와 전용 피처 `srtm_elevation`을 사용합니다. 다른 로컬 전용 자료가 섞이면 해당 결과 전체의 공유가 차단됩니다.

서울 SRTM 정제본에서 위도 등 일부 열만 사용자 피처로 선택해도 원본·정제본의 `manifest.json`과 Parquet 메타데이터에 표시된 `local_only`를 확인합니다. 하나라도 로컬 전용이면 생성된 월별 학습셋의 Drive 게시를 차단합니다. 이전 버전에서 사용자 피처로 SRTM을 사용한 학습셋은 공유 전에 입력 제한을 확인하고 다시 생성하세요.

- 학습셋을 게시할 때 입력 경로와 확장자(`.img`, `.dem`, `.dt0`~`.dt2`), 월별 manifest, 피처·정답 Parquet의 열과 메타데이터를 확인합니다.
- 학습·검증 월 중 하나라도 로컬 전용이면 모델 manifest와 Optuna Study에 `local_only: true`를 기록합니다. Study를 재개하거나 추천 설정을 복사해 다시 학습해도 이 제한이 유지됩니다.
- 재검증과 독립 테스트도 원본 모델 또는 평가 월이 로컬 전용이면 결과를 로컬에만 저장합니다. 평가 월의 manifest를 확인할 수 없는 경우에도 Drive 게시를 건너뜁니다.
