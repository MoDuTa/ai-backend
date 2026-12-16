# MoDuTa AI Backend

모두타의 예측·재배치 지원 AI 서비스입니다

팀원과 코딩 에이전트가 수집·정제·학습 작업을 이어갈 때는 [작업 가이드](AGENTS.md)를 참고하세요.

## 폴더 구조

```text
ai-backend/
├─ src/ai_backend/
│  ├─ config/datasets.toml # Drive 데이터 경로, 기간 기준, 선택 피처 정의
│  ├─ drive/            # Google OAuth, 카탈로그 조회, 실행 PC별 작업 요청·진행 이력 저장
│  │  └─ worker.py      # 지정 PC의 대기 요청 감지, 진행 이력과 게시 복구
│  ├─ preprocessing/    # 원본 데이터 정제 및 대여소별 10분 실적 집계
│  │  └─ sdot.py         # S-DoT 유동인구를 대여소·요일·10분대별로 정리
│  ├─ features/         # 평균 이용량 계산 및 학습 입력 생성
│  │  ├─ dataset_catalog.py       # 수록 기간과 실제 한 행 조회
│  │  ├─ monthly_inputs.py        # 월별 필수 입력과 선택 피처 탐색
│  │  ├─ monthly_context.py       # 교통·행사 피처 집계
│  │  ├─ monthly_quality.py       # 대여소·시각 키, 결측률, 정답 확보율 검사
│  │  └─ build_monthly_dataset.py # 월별 피처·정답 파일 생성
│  ├─ training/         # 정답 생성, 학습 및 평가
│  │  ├─ build_targets.py         # 두 30분 구간의 대여·반납 정답 생성
│  │  ├─ model_c_data.py         # 월별 피처·정답 결합과 범주 인코딩
│  │  ├─ model_c_metrics.py      # 대여·반납량 및 실측 재고 검증
│  │  ├─ model_catalog.py        # 로컬·공유 Drive 모델 실행 탐색
│  │  ├─ run_history.py          # 로컬 MLflow 실행 기록과 Drive 공유
│  │  ├─ evaluate_model_c.py     # 저장된 모델로 월별 데이터 재검증
│  │  ├─ train_model_c.py        # 모델 C 학습·검증과 파일 저장
│  │  ├─ worker_model.py         # 공유 입력 버전 확인, 모델 C 실행과 결과 게시
│  │  ├─ study_sharing.py        # 완료 Study의 Drive 게시·검증·조회
│  │  ├─ tuning_origin.py         # 재학습에 사용한 원본 Study·Trial 식별
│  │  ├─ tuning_comparison.py     # 기본·튜닝 모델의 학습 조건 확인
│  │  ├─ tuning_space.py         # 알고리즘별 Optuna 탐색 범위 및 조건 검증
│  │  ├─ tuning_storage.py       # 로컬 SQLite Study 저장·재개
│  │  ├─ tuning_tracking.py      # MLflow Study와 Trial 실행 기록
│  │  └─ tune_model_c.py         # 한 Study에서 네 회귀 모델의 공통 설정 탐색
│  ├─ prediction/       # 최신 입력 조회, 모델 추론 및 결과 저장
│  ├─ flows/            # Prefect 워크플로와 실행 주기
│  │  ├─ training_pipeline.py # 정제·생성·품질·학습·검증·공유 실행
│  │  ├─ tuning_pipeline.py   # Optuna 실행 및 Prefect 재시도
│  │  └─ workflow_state.py    # 요청과 단계별 상태·재시도 기록
│  ├─ ui/               # NiceGUI 학습 관리 화면
│  │  ├─ dashboard.py   # 데이터·학습·성능 검증·워크플로우 탭
│  │  ├─ remote_dashboard.py # 원격 6개 탭, Google 로그인과 PC별 작업 이력
│  │  ├─ training_months.py         # 연도별 학습 월과 검증 기간 선택
│  │  ├─ training_settings_form.py  # 알고리즘별 기본·사용자 정의 설정 화면
│  │  ├─ training_settings_state.py # 화면별 설정과 알고리즘별 편집값
│  │  ├─ tuning_form.py          # 손실함수 후보·탐색 범위·Trial 수 설정
│  │  ├─ tuning_workspace.py     # 로컬 Study 실행과 이력 조회
│  │  ├─ tuning_results.py       # Trial 진행률·점수 추이와 추천 설정 재사용
│  │  ├─ tuning_studies.py       # 실행 중인 Study의 저장 상태 조회
│  │  ├─ model_c_results.py # 실시간 학습 진행과 저장된 검증 결과
│  │  ├─ model_validation.py # 성능 검증 탭과 모델 상세
│  │  ├─ data_workspace.py # Drive 목록, 예시 행, 월별 데이터셋 생성
│  │  └─ workflow_workspace.py # Prefect 실행·기록 조회·이어 실행
│  └─ api/              # FastAPI 예측 결과 조회
├─ scripts/             # 수동 실행 스크립트와 스모크 테스트
├─ tests/               # 자동화 테스트
├─ data/                # 로컬 데이터 작업 폴더, Git 제외
└─ pyproject.toml       # Python 프로젝트와 의존성 설정
```

정제부터 운영까지 아래 순서로 구현합니다.

1. `preprocessing/`에서 대여·반납 실적, 정각 실측 재고, 교통 승하차 및 문화행사 자료를 정리합니다.
2. `features/`에서 0건과 결측을 구분하고 예측 기준 시각 이전 기록으로 평균 대여·반납량을 계산합니다. 월별 학습셋 생성에서는 달력·공휴일, 날씨, 주변 교통·행사·유동인구 정보를 선택해 대여소와 기준 시각에 연결합니다.
3. `training/`에서 모델 C의 0~30분과 30~60분 대여량·반납량 정답으로 선택한 알고리즘(LightGBM·XGBoost·CatBoost·Random Forest)의 회귀 모델 4개를 학습합니다. 현재 재고에 예상 반납량을 더하고 예상 대여량을 빼서 재고를 계산합니다. 정각에서 시작한 60분 예측은 다음 정각 실측 재고가 있는 경우 평가합니다.
4. 운영 단계에서는 `prediction/`에 최신 입력의 추론을, `flows/`에 정제·학습 실행과 10분 예측 주기를, `api/`에 예측 결과 조회를 연결할 계획입니다.

### Google Drive API 연결 확인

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

### Drive 작업 요청과 진행 상태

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
uv run --locked --env-file .env python -m ai_backend.drive.jobs submit --worker desktop --operator tester --algorithm catboost --profile features-holidays-weather-precipitation --train 2024-01 2024-02 --validate 2024-03 --title "서울 수요 예측"
uv run --locked --env-file .env python -m ai_backend.drive.jobs list --worker desktop
$job = Read-Host '등록할 때 출력된 job-으로 시작하는 ID'
uv run --locked --env-file .env python -m ai_backend.drive.jobs show --worker desktop --job $job
```

- `bike-ai/jobs/<worker_id>/<job_id>/request.json`이 있으면 대기(`queued`, 차수 0)로 봅니다. 진행 상태는 `status-000001.json`부터 새 파일로 추가합니다. 시간은 UTC입니다. 진행률은 줄일 수 없으며 자주 쓰는 대신 단계가 바뀔 때 기록하는 것을 권장합니다. 메시지와 제목은 공유되므로 인증 정보나 로컬 경로를 넣지 마세요.
- `--revision`에는 조회한 현재 차수를 입력합니다. 진행 중(`running`)은 0~99%, 성공(`succeeded`)은 100%와 실제 모델의 `--run-id`가 필요합니다. 실패(`failed`)와 취소(`cancelled`)는 마지막 진행률을 기록합니다. 종료 후에는 변경할 수 없습니다.
- [미리 발급한 Drive ID](https://developers.google.com/workspace/drive/api/guides/create-file)를 같은 차수에서 재사용해 중복 쓰기를 차단합니다. 시작 기록에 성공한 Worker만 학습을 실행해야 합니다. 충돌이나 통신 오류가 발생하면 먼저 `show`로 재조회하세요. 요청이 게시되지 않은 경우에만 같은 PC와 같은 `--job` ID로 등록을 재시도하세요.
- 새 작업은 예약한 ID로 폴더를 만들고 폴더 속성에 첫 요청 파일 ID를 보관합니다. 기존 형식의 요청도 조회·갱신할 수 있습니다. 웹·CLI·Worker를 함께 업데이트하세요.
- 같은 OAuth 앱이 생성한 동명 폴더가 여러 개면 내용이 있는 한 곳을 우선하며 모두 빈 경우에는 ID순으로 한 곳을 선택합니다. 여러 폴더에 내용이 있으면 기록 보존을 위해 중단합니다. 이 경우 관리자가 기존 기록과 PC 동기화 경로를 확인해야 합니다. 폴더를 임의로 삭제하거나 요청 파일을 옮기지 마세요.

### PC Worker 실행

실행 PC에서 Worker를 켜면 웹과 CLI에서 등록한 학습 요청을 확인합니다. 요청과 상태는 Drive API로 처리하고 학습셋과 모델은 데스크톱용 Google Drive의 동기화 폴더를 사용합니다. 학습 중 요청 웹을 닫아도 Worker는 계속 실행됩니다.

일반 학습과 워크플로우(재개 포함)는 99%에서 Drive API로 실행 기록·모델·검증 결과의 SHA-256을 대조합니다. 동기화를 기다리는 중 Worker를 다시 켜면 게시 확인부터 이어갑니다. 지도 재생 자료 저장 직후 중단된 경우에는 같은 요청의 모든 조각이 기록된 체크섬과 일치해야 재계산 없이 결과를 복구합니다.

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
- **학습** 시 실행 시점의 Drive 체크섬을 실제 입력과 대조합니다. 모델 4개와 지표는 `data/models/model_c/<run_id>/`에, 실험은 로컬 MLflow에 기록합니다. 진행률은 주요 단계별로 표시됩니다.
- **게시** 시 `bike-ai/models/<알고리즘>/<run_id>/`에 결과를 저장합니다. Drive API에서 `run.json`, `artifacts/`의 모델 4개, `manifest.json`, `metrics.json`의 SHA-256이 모두 일치해야 완료 처리합니다. 99%에 머물면 PC의 Drive 동기화를 확인하세요.
- **복구** 시 같은 PC·ID·모델 경로를 사용합니다. `--once`에서 학습 결과의 동기화 확인이 기본 180초를 넘기면 종료 코드 2를 반환합니다. `--sync-timeout`으로 조정할 수 있습니다. 모델 폴더 아래 `.worker-*.json`은 진행 중인 작업의 로컬 기록입니다. 재시작 시 완성된 모델은 재학습 없이 게시를 이어가고 저장 전에 중단된 학습은 실패로 정리합니다. 실패한 학습은 새 요청으로 등록합니다.

### 원격 학습 관리 서버

[원격 관리 화면](http://127.0.0.1:8081)은 로컬과 같은 여섯 탭을 제공합니다. 웹 서버는 Drive API로 목록·결과를 조회하고 요청을 저장합니다. PC Worker는 동기화된 파일과 로컬 MLflow·Prefect로 계산합니다. 팀원은 웹만 쓸 때 Python이나 Drive 동기화 앱을 설치할 필요가 없습니다. 실행 PC가 꺼져 있어도 저장된 자료와 이력을 볼 수 있고 새 요청은 대기합니다. **원격 웹**에서만 Google 로그인을 적용합니다.

1. 서버의 Drive 접근용으로 위의 `login --jobs`를 완료하거나 서버 전용 인증 정보를 설정합니다. 웹 로그인도 `MODUTA_GOOGLE_CLIENT_FILE`의 웹 클라이언트를 사용하며, 접속자에게는 `openid email`만 요청합니다.
2. `.env`에 `ALLOWED_EMAILS=member1@gmail.com,member2@example.org`처럼 Google 계정 이메일을 등록합니다. 빈 목록이나 잘못된 형식은 시작을 차단합니다. 변경 후 서버를 재시작합니다. Google OAuth 앱이 테스트 중이면 해당 계정도 Google의 테스트 사용자 목록에 등록합니다.
3. Google Cloud의 웹 클라이언트에 **접속 주소 + `/auth/google/callback`** 을 승인된 리디렉션 URI로 추가합니다. 기본 주소는 `http://127.0.0.1:8081/auth/google/callback`입니다. 기존 Drive 인증 주소를 쓰려면 `PORT=8080`으로 설정하고 로컬 대시보드와 Drive 로그인 명령이 8080을 사용하지 않을 때 실행합니다. 포트를 바꾸면 Google에 등록한 주소도 일치해야 합니다.
4. 실행 대상 PC의 ID를 `MODUTA_WORKER_IDS=desktop,laptop`처럼 등록하고 [Drive 작업 요청과 진행 상태](#drive-작업-요청과-진행-상태)의 `init`으로 각 PC 폴더를 준비합니다. 설정된 목록은 접속 상태를 나타내지 않습니다. 비워 두면 실행 PC가 필요한 요청을 제출할 수 없습니다. 허용 계정은 등록된 모든 PC의 요청과 이력을 공유합니다. 로그인한 이메일이 `operator_id`로 Drive 요청 및 학습 기록에 남습니다.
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

- 피처 조합과 학습 월, 그 이후의 연속된 검증 월, 알고리즘을 선택합니다. LightGBM·XGBoost·CatBoost·Random Forest에서 기본값, 사용자 설정, Optuna 탐색을 지원합니다. 실행 제목·설명과 MAE·MSE·RMSE를 선택할 수 있습니다. 서버는 `training_sets/features-*/YYYY-MM/`에서 `manifest.json`, `features.parquet`, `targets.parquet`이 각각 하나씩 있고 비어 있지 않은지 확인합니다. 파일 내용과 체크섬 검증은 실제 학습 단계에서 필요합니다.
- **학습 요청 등록**은 지정한 PC의 대기열에 요청 한 건을 저장합니다. 전송 도중 응답이 끊기면 같은 화면에서 **같은 요청 다시 확인**을 눌러 동일 ID로 재시도합니다. 창을 닫았으면 이력부터 확인합니다. **이력 새로고침**으로 요청별 상태, 진행률, 최종 갱신 시각과 모델 ID를 볼 수 있습니다.
- 기존 로컬 대시보드의 **학습 시작**은 이 대기열을 거치지 않고 해당 PC에서 바로 실행됩니다.

#### 원격 탭별 사용법

| 탭 | 웹에서 할 일 | PC Worker가 필요한 작업 |
| --- | --- | --- |
| 데이터 목록·생성 | 지역을 선택해 Drive 목록을 새로고침합니다. 등록 표·하위 폴더를 탐색하고 공유 월별 학습셋의 생성 정보와 품질을 확인합니다. | 첫 파일 한 행 미리보기, 사용자 피처 등록, 서울 월별 학습셋 생성과 공유 |
| 학습 | 서울 공유 학습셋과 PC를 선택합니다. 작업 이력에서 요청 상세와 튜닝 상위 20개 결과를 보고 추천 설정을 다시 불러옵니다. | 일반 학습, Optuna 탐색과 Study 공유 |
| 성능 검증 | Drive 모델을 최대 5개 선택해 저장 지표와 상세를 확인합니다. 검증 조건이 일치할 때만 MAE 차트를 그립니다. | 한 모델의 재검증 또는 독립 테스트와 MLflow 기록·게시 |
| 워크플로우 | 학습 월·연속 검증 월·피처·알고리즘을 선택합니다. | 서울 Prefect 정제·생성·품질 검사·공유·선택적 튜닝·학습·검증 |
| 자동 수집 현황 | 서울·대전 일별 공개 현황을 조회합니다. 원격 복구는 서버에 MODUTA_RECOVERY_TOKEN을 설정하고 ALLOWED_EMAILS와 MODUTA_RECOVERY_ALLOWED_EMAILS 양쪽에 등록한 계정만 사용합니다. 쉼표로 구분하며 복구 목록이 비어 있으면 조회만 허용합니다. | 없음. 복구는 GitHub Actions에서 실행됩니다. |
| 시뮬레이션 | 서울 하루 지도 재생, 마일리지 없음과 고정 지급 비교, 이전 요청 ID로 완료 결과 열기를 지원합니다. | 새 재생 자료 생성 및 최대 31일 정책 비교. 원격 강화학습은 지원하지 않습니다. |

**작업 이력**은 상단 실행 PC와 학습 탭에서 확인합니다. 최근 대기·진행 요청 5건은 학습 탭을 보는 동안 30초마다 갱신합니다. 다른 사람이 등록한 새 요청은 이력 새로고침으로 가져옵니다. 본인이 등록한 대기 요청만 취소할 수 있습니다. 이미 시작된 작업은 취소되지 않습니다.

- 대전은 Drive 자료 탐색과 사용자 피처 등록 및 수집 현황을 지원합니다. 학습셋 생성과 모델 학습은 이 브랜치의 서울 파이프라인을 사용합니다.
- 사용자 피처를 등록할 때는 지역과 원본·정제 상대 경로, 키, 실제 사용 가능 시각과 수치 열을 지정합니다. Worker가 검사·저장한 뒤 동기화가 끝나면 목록을 갱신합니다. 로컬 전용 자료는 원격에 등록하지 않습니다.
- 워크플로우가 실패하면 **같은 계정과 실행 PC**에서 최초 요청의 `job-…`을 입력하고 **실패 단계부터 재개**를 누릅니다. 원본 작업 기록이 만들어지기 전에 실패한 경우에는 입력을 고쳐 새 요청을 등록합니다. PC의 모델 상위 폴더 아래 `remote_jobs/<작업 ID>/`에 월별 작업과 진행 상태가 남습니다. 임의로 삭제하면 해당 실행을 재개할 수 없습니다.
- 새 정책 재생은 같은 비교 조건으로 다시 계산하고 이전 집계와 다르면 중단합니다. 하루 재생용 대여소 좌표·구간과 제안 내역은 Drive의 `simulation/replays/<작업 ID>/` 아래에 압축 조각으로 보관합니다. 하루 JSON 한도는 압축 전 24 MiB입니다. 웹에서 체크섬을 확인한 뒤 엽니다. PC가 파일을 쓴 직후에는 동기화에 시간이 걸릴 수 있습니다. 자동 삭제하지 않으므로 보관이 필요한 요청의 조각은 유지하세요.
- 기존 실행 이력은 그대로 읽습니다. **기존 Worker를 먼저 종료하고 서버와 모든 Worker를 같은 커밋으로 맞춘 뒤 새 요청을 등록하세요.** 기본 학습과 연결 확인 기록은 기존 형식을 유지합니다. 새 설정을 쓴 학습과 확장 작업은 Drive 작업 폴더에 modutaJobs=2로 표시됩니다. 이전 버전으로 되돌리면 이 폴더는 목록에서 제외되며 대기 중인 확장 작업은 새 Worker에서 다시 처리할 수 있습니다. Windows에서는 로컬 작업 경로가 길면 SQLite와 MLflow 기록에 실패할 수 있으므로 프로젝트와 임시 폴더의 경로를 짧게 유지합니다.

#### Render 배포 확인

기존 서비스를 유지하며 배포 브랜치에 변경을 반영한 뒤 다음 설정을 확인합니다. 새 인스턴스나 별도 DB는 필요하지 않습니다.

| 항목 | 값 |
| --- | --- |
| Build Command | `uv sync --locked --only-group web` |
| Start Command | `uv run --no-sync python -m ai_backend.ui.remote_dashboard` |
| Python 모듈 경로 | `PYTHONPATH=src` |
| 상태 검사 | `/login` |
| 비밀 파일 | 웹 OAuth JSON을 비밀 파일로 마운트하고 실제 절대 경로를 `MODUTA_GOOGLE_CLIENT_FILE`에 지정 |
| Drive | `MODUTA_DRIVE_FOLDER_ID`, `MODUTA_DRIVE_JOBS_REFRESH_TOKEN` |
| 웹 | `MODUTA_WEB_ORIGIN`, `ALLOWED_EMAILS`, `MODUTA_WORKER_IDS` |

배포 전에는 웹 전용 환경에서 `python tests/smoke_remote_web.py`로 외부 접속 없이 화면 구성을 확인합니다. 배포 후 허용 계정으로 로그인하고, 공유 학습셋 조회 → 실행 PC의 작은 요청 1건 → 작업 이력 갱신 → 다른 브라우저에서 같은 결과 조회 순으로 실제 연결을 점검합니다. 큰 원본과 모델 파일은 웹 프로세스에 복사하지 않습니다.

### 학습 관리 화면

프로젝트 루트에서 실행한 뒤 [로컬 학습 관리 화면](http://127.0.0.1:8080)을 엽니다. 다른 포트는 `--port 8081`처럼 지정합니다.

```powershell
uv run --locked python -m ai_backend.ui.dashboard
```

월별 학습셋 생성, 학습, 재검증, 정각 재고 및 교통 승하차 정제의 DuckDB 메모리 한도는 기본 `2GB`입니다. PC의 여유 메모리에 맞게 `.env`의 `MODUTA_DUCKDB_MEMORY_LIMIT`를 조정하고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 실행합니다. 실행 중인 화면에 적용하려면 대시보드를 다시 시작합니다. 이 값은 DuckDB 버퍼의 한도이며 Python 프로세스 전체 메모리 사용량은 더 클 수 있습니다. [DuckDB 메모리 설정](https://duckdb.org/docs/current/configuration/pragmas#memory-limit)

**데이터 목록·생성** 탭에서 공유 Drive의 `bike-ai` 폴더를 지정합니다. 시작 경로는 `--drive-root`나 `MODUTA_DRIVE_ROOT`로 지정할 수도 있습니다. 화면에서 연결한 경로는 같은 브라우저에 저장합니다. 시작 시와 **목록 새로고침**을 누를 때 `raw/`와 `processed/`의 파일을 탐색합니다. **보유 데이터**에서 원본·정제 파일, 설정한 학습셋 폴더와 공유 Drive의 `training_sets/`를 확인합니다. 등록된 데이터는 설명과 수록 기간 기준을 표시하고, 새 경로는 **미등록**으로 표시합니다. 지원 형식의 파일은 실제 한 행을 미리 볼 수 있습니다.

상단 **지역**에서는 **서울**과 **대전**만 선택할 수 있습니다. 서울은 기본 선택이며 기존 경로의 서울 자료와 공통 입력을 사용합니다. 대전은 연결된 Drive에 `regions/daejeon/` 폴더가 있으면 표시되며 해당 지역의 자료와 공유 학습셋을 보여줍니다. 전국 API의 `page_*.json.gz`도 실제 행을 미리 볼 수 있습니다. 월별 학습셋 생성, 학습, 성능 검증과 워크플로우는 서울에서 실행합니다.

월을 고르면 그 월에 사용할 수 있는 입력과 입력별 파일명·생성되는 피처 컬럼·한국어 의미를 표시합니다. 대여소 기준판과 월별 10분 대여·반납 집계는 필수이며, 공휴일 원본과 정제된 날씨·강수형태·버스·지하철·행사·S-DoT는 해당 월 자료가 준비되면 선택할 수 있습니다. 기본 데이터의 설명과 경로는 [데이터 등록 파일](src/ai_backend/config/datasets.toml)에 관리합니다.

#### 미등록 파일에서 사용자 피처 만들기

1. 상단에서 지역을 고른 뒤 **보유 데이터**에서 미등록 자료를 선택하고 **사용자 피처 만들기**를 엽니다. UTF-8 CSV·CSV.GZ 또는 Parquet에서 같은 형식의 파일을 고릅니다.
2. 대여소 번호, 기상 격자 또는 전체 대여소 공통 중 연결 기준을 고릅니다. 실제 공개·이용 가능 시각 열, 수치 열과 값의 최대 유지 시간을 지정하고 저장합니다.
3. 월을 고르면 **사용 가능 입력**에서 피처 묶음을 선택할 수 있습니다. **워크플로우 → 추가 피처**에서도 선택할 수 있습니다.

공유 Drive의 `regions/<지역>/config/custom_features/`에 묶음별 JSON을 저장합니다. **등록한 사용자 피처**에서 해당 지역의 묶음을 조회할 수 있습니다. 정의에는 Drive 기준 상대 경로를 기록합니다. 서울 학습셋에는 예측 시각까지 공개된 최신 값이 유지 시간 안에 있으면 붙이고, 값이 없으면 `NULL`입니다. 같은 키·시각의 행이 중복되면 학습셋 생성 중 오류를 표시합니다. 월별 manifest에는 사용한 피처 정의, 출력 열, 정의와 원본의 체크섬을 함께 기록합니다. 다른 PC에서는 같은 Drive를 연결하고 목록을 새로고침하면 됩니다.

전국 API의 `page_*.json.gz`는 지역에 맞는 열과 결합 키를 갖춘 표로 정제한 뒤 등록합니다. CLI에서는 생성·워크플로우 명령의 `--features`에 JSON 파일명 확장자를 뺀 `custom_...` ID를 지정할 수 있습니다.

#### 월별 학습셋 생성

**월별 데이터셋 생성**을 누르면 입력 확인, 피처 생성, 정답 생성, 품질 검사, 파일 저장 단계가 표시됩니다. 중복 또는 유효하지 않은 대여소·10분 시각 키가 있거나 입력과 연결할 수 있는 유효한 정답이 하나도 없으면 생성을 중단합니다. 성공한 결과는 `data/training_sets/features-<조합>/YYYY-MM/` 아래에 네 파일로 저장하고, 같은 조합·월 경로로 `bike-ai/training_sets/`에 공유합니다.

| 파일 | 내용 |
| --- | --- |
| `features.parquet` | 대여소·10분 예측 시각별 피처 |
| `targets.parquet` | 두 30분 구간의 실제 대여·반납 정답 |
| `manifest.json` | 학습셋 ID, 피처 조합, 생성 코드의 Git 커밋과 변경 여부, 입력 파일 경로와 SHA-256 |
| `quality.json` | 피처 또는 유효 정답이 없는 날짜, 피처별 결측률, 정답별 유효 행 수와 전체 피처 행 대비 확보율 |

보유 목록에서 생성된 학습셋을 선택하면 품질과 입력 버전을 확인할 수 있습니다. 이미 만든 로컬 학습셋을 공유하거나 자동 공유를 다시 시도하려면 상세 화면에서 **Drive에 공유**를 누릅니다. 같은 조합·월에 다른 공유본이 있으면 기존 공유본과 로컬 결과를 보존하고 오류를 표시합니다. CLI에서는 `uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "<경로>" --month 2024-05 --features weather subway events`로 실행합니다. CLI에서 공유 Drive에 직접 저장하려면 `--output-dir`로 `bike-ai/training_sets` 경로를 지정합니다.

`--features` 없이 CLI를 실행하면 기존 기본 피처와 기존 월별 경로를 사용합니다. `--features`만 넣으면 필수 입력과 기본 달력 피처로 생성합니다.

대여소 기준판은 기준월 시작일과 게시 다음 날 중 늦은 날부터 사용합니다. 시간별 실황은 1시간 뒤부터 입력으로 사용합니다. 교통 피처는 선택한 월 시작 직전 56일의 같은 요일·시간대 평균입니다. 행사 피처는 행사일이 확인된 주변 일정의 당일 개수를 집계합니다. 일정 보관본은 당시 공개 시점 이력이 없어, 행사 피처를 사용한 평가에는 그 제약이 있습니다.

월별 정답은 연속된 10분 구간 세 칸을 합산합니다. 공유 Drive의 `processed/bike/seoul/features/`에 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`이 모두 있으면 [운영·수집 구간](#10분-이용량과-학습-정답)과 10분 집계 월 파일을 사용합니다. 두 근거로 확인된 빈 구간은 0건으로 채우고 미확인 구간은 결측으로 둡니다. 근거 파일이 빠져 있으면 집계에 실제로 기록된 구간만 사용합니다. 다음 달 집계 파일이 있으면 말일의 정답을 만들 때 다음 달 첫 50분까지 확인합니다. 기존 월별 학습셋을 다시 만들려면 다른 출력 폴더를 지정합니다.

**학습** 탭에서 모델 C 한 번의 학습을 실행합니다.

1. **학습셋 위치**와 **피처 조합**을 고릅니다. 팀원이 공유한 학습셋은 같은 Drive를 연결하고 **학습셋 새로고침**을 누르면 나타납니다.
2. 연도별로 학습 월을 고르고 검증 시작·종료 월을 지정합니다. 연도를 바꿔도 선택한 월은 유지됩니다. 학습 월은 검증 시작보다 앞서야 하고 검증 구간의 모든 월에 학습셋이 있어야 합니다.
3. **LightGBM**, **XGBoost**, **CatBoost**, **Random Forest** 중 하나를 고릅니다. **기본 설정**에서 적용값을 확인하거나 **사용자 정의**에서 손실함수와 알고리즘별 설정을 바꿉니다. 예를 들어 CatBoost의 Huber 손실을 고르면 경계값 `delta`가 나타납니다. 알고리즘을 오가도 같은 화면에서 입력한 값이 유지됩니다. **기본값으로 초기화**는 선택한 알고리즘에만 적용됩니다.
4. **검증 기준 → 모델 선택 지표**에서 MAE(기본값)·MSE·RMSE 중 하나를 고릅니다. 예를 들어 학습 손실함수를 Poisson으로 설정하고 검증 MSE로 모델을 비교할 수 있습니다.
5. **실행 요약 → 실행 제목**에 실험 이름을 입력합니다(선택, 최대 80자). 비워 두면 학습 시작일(KST, `YYYY-MM-DD`)을 사용합니다. 제목이 없는 이전 기록도 날짜로 표시합니다. 학습 CLI에서는 `--run-title "서울 1월 날씨 비교"`로 지정할 수 있습니다.
   제목 아래 **실행 설명**에 실험 목적이나 변경점을 여러 줄로 작성할 수 있습니다(선택, 최대 500자). CLI에서는 `--run-description "강수형태를 추가해 비 오는 날의 오차 비교"`로 지정합니다. **성능 검증 → 모델 목록**에서 모델을 선택하면 상세정보에 설명이 표시됩니다. 설명은 MLflow와 Drive 공유본에도 포함됩니다.
6. **실제 적용 설정**에서 파라미터를 확인하고 **학습 시작**을 누릅니다. **작업 진행**에서 네 모델의 학습과 검증·저장 결과를 확인할 수 있습니다. 제목은 모델 manifest와 MLflow에 저장되고 Drive에도 공유됩니다. **성능 검증**에서 같은 알고리즘의 제목이 겹치면 시각으로 구분합니다. 모델 상세의 **실행 ID와 저장 위치**에서 고유 ID와 경로를 확인할 수 있습니다.

대시보드 서버가 실행 중이면 브라우저를 새로고침하거나 닫았다가 다시 열어도 **학습 → 작업 진행**에서 현재 작업 또는 마지막 작업의 결과를 확인할 수 있습니다. 같은 대시보드 서버에 연결된 브라우저에서 같은 진행 상태를 표시합니다. 대시보드 서버를 재시작하면 진행 화면의 기록은 초기화됩니다.

`train_model_c.py`는 피처와 정답을 대여소·시각 키로 결합합니다. 검증 기간의 거래를 학습 정답에 섞지 않도록 경계를 넘는 정답은 제외하고, 각 모델의 결측 정답을 따로 제외합니다.

같은 실행에서 사용하는 모든 학습·검증 월의 `manifest.json`에 같은 `target_basis`가 있어야 합니다. 기준이 다르거나 확인할 수 없으면 해당 월을 표시하고 실행을 중단합니다. 결과 모델의 manifest에도 사용한 정답 기준을 저장합니다.

실행마다 `data/models/model_c/run-*/`에 모델 4개(LightGBM은 `.txt`, XGBoost는 `.ubj`, CatBoost는 `.cbm`, Random Forest는 `.skops`), 피처 순서와 범주 인코딩의 `manifest.json`, 월별·전체 대여·반납 지표의 `metrics.json`을 저장합니다. `--models-dir`로 저장 위치를 변경할 수 있습니다.

**성능 검증** 탭에서 설정 모델 폴더 또는 공유 Drive의 `bike-ai/models/<알고리즘>/run-*/` 번들을 고릅니다. **일반 재검증**은 학습에 사용한 마지막 월 이후의 자료에서 실행할 수 있습니다. **독립 테스트**는 모델과 설정 선택에 사용한 마지막 검증 월까지 지난 자료에서만 실행합니다. 예를 들어 1~6월 학습, 7~8월 검증이면 8월은 재검증할 수 있고 독립 테스트는 9월부터 가능합니다.

대여·반납 네 타깃별로 음수 예측을 0으로 보정하고 유효한 정답이 있는 동일 행에서 MAE·MSE·RMSE를 계산합니다. 여러 달을 평가하면 타깃별로 해당 기간의 모든 표본을 합산합니다. 모델 선택 점수는 네 타깃 점수의 산술평균입니다. RMSE는 각 타깃에서 제곱근을 구한 뒤 평균냅니다. 타깃 하나라도 평가 표본이 없으면 개별 지표와 표본 수만 보고합니다. 60분 실측 재고 오차와 재고 기준 모델 비교는 별도로 제공합니다.

**모델 비교**는 지역, 평가 구분, 피처 조합, 월별 학습셋 버전, 정답·점수 계산 기준과 타깃별 표본이 일치하는 결과를 선택한 지표의 오름차순으로 비교합니다. 과거 실행은 보관된 지표를 조회할 수 있습니다. 새 실행의 `manifest.json`에는 선택한 지표와 사용한 데이터 버전이, `metrics.json`에는 타깃별 점수·평균·표본 수가 저장됩니다. MLflow에도 같은 지표와 점수가 기록됩니다. 일반 검증 지표는 `validation/`, 독립 테스트는 `test/` 아래에서 확인합니다. 학습 CLI와 Prefect CLI에서는 예를 들어 `--selection-metric mse`로 기준을 지정합니다.

재검증은 선택한 모델의 식별자와 일치하는 로컬 사본을 불러옵니다. 검증 월의 정답 기준은 피처·정답 Parquet과 함께 복사한 `manifest.json`에서 읽습니다.

공유할 모델은 네 정답별 모델 파일과 `manifest.json`을 함께 보관합니다. 기존 `.txt` LightGBM 실행을 읽을 수 있습니다. 외부에서 학습한 CatBoost `.cbm`과 XGBoost `.json`·`.ubj`도 같은 Model C 피처·정답 구조와 manifest를 갖추면 검증할 수 있습니다. CatBoost는 범주형 컬럼과 학습 시 사용한 `category_missing_token`이 필요하며, XGBoost는 범주형 컬럼과 `category_values`가 필요합니다. XGBoost 모델에 정수 범주의 자료형이 저장되어 있으면 재검증할 때 해당 자료형을 복원합니다. 저장된 `metrics.json`이 있으면 기존 지표도 표시합니다.

#### 실행자와 MLflow 학습 이력

`.env.example`의 `MODUTA_OPERATOR_ID`와 `MODUTA_OPERATOR_NAME` 항목을 각 PC의 `.env`에 채웁니다. 같은 팀원은 기기가 달라도 같은 ID를 사용합니다. `.env`를 불러오면 학습 버튼 옆에 실행자가 표시되고, 성능 검증 탭의 **실행자** 필터에서 해당 모델을 찾을 수 있습니다. 기존 모델이나 실행자 설정이 비어 있는 경우에는 **미기록**으로 표시합니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.ui.dashboard
```

- **로컬 MLflow**는 `data/mlflow/tracking.db`와 같은 폴더 아래의 아티팩트 폴더를 사용합니다. 위치는 `MODUTA_MLFLOW_DIR`로 지정할 수 있습니다. 학습과 재검증마다 실행자, 시작·종료 시각, 모델 설정, 검증 지표를 저장합니다. 월별 입력의 피처·정답 Parquet 내용을 SHA-256으로 식별해 MLflow의 데이터셋 입력과 manifest에 남깁니다. 검증 월에는 전체 피처와 정답을 로컬 임시 폴더로 복사해 체크섬과 지표 계산에 같은 파일을 사용합니다. 복사 중 원본 변경이 감지되면 다시 실행해야 합니다. 임시 사본은 실행 종료 시 정리됩니다.
- **모델 버전**은 모델 C 파일 4개를 묶는 모두타 `run_id`입니다. 로컬 `data/models/model_c/run-*/`의 기존 레이아웃에 `run.json`을 추가합니다. 공유 Drive가 연결돼 있으면 `bike-ai/models/<알고리즘>/run-*/`에 MLflow 내보내기 형식의 `run.json`과 `artifacts/`를 게시합니다.
- **모델 목록**은 같은 실행의 Drive·로컬 사본을 한 번만 표시합니다. Drive 사본의 `metrics.json`을 읽을 수 없으면 같은 실행의 로컬 지표를 읽습니다. 실행 ID가 없는 외부 모델은 실행자, 생성 시각, 검증 월로도 실행을 구분합니다.
- **재검증 이력**은 모델 파일, 인코딩 설정, 실행 정보에서 계산한 식별자에 연결합니다. 공유 Drive의 `bike-ai/models/evaluations/<모델 식별자>/eval-*/`를 조회합니다. 이전 형식의 이력은 모델 목록에서 대상이 하나로 확인될 때 표시합니다.

다른 PC의 웹은 공유 Drive 파일에서 실행 이력을 조회합니다. 자신의 로컬 MLflow에도 복원하려면 공유 실행 폴더를 지정합니다. 가져올 때 새 MLflow ID가 발급되며, 모두타 실행 ID와 원래 실행 시각을 유지합니다. 완료 기록을 재사용할 때와 복사 직후에 Drive와 로컬 MLflow의 필수 산출물 SHA-256을 대조합니다. 로컬에 파일이 빠졌거나 내용이 다르면 같은 가져오기 실행 ID로 복구합니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.training.run_history import "<공유 Drive 실행 폴더>"
uv run --locked --env-file .env python -m ai_backend.training.run_history publish "<로컬 완료 실행 폴더>" --drive-root "<bike-ai 폴더>"
```

두 번째 명령은 Drive 게시에 실패했을 때 로컬의 완료 실행을 다시 공유하는 데 사용합니다. 기본 위치의 추적 데이터를 MLflow 웹 UI로 열려면 `uv run --locked mlflow ui --backend-store-uri sqlite:///data/mlflow/tracking.db`를 실행합니다.

웹 학습 탭과 학습 CLI는 MLflow 추적에 실패하면 경고를 표시하고 모델과 검증 결과를 로컬에 저장합니다. Drive 자동 게시에는 MLflow 완료 기록이 필요합니다. Prefect 통합 워크플로우는 학습 단계의 추적 오류를 실패로 기록합니다.

모델 비교의 실행 목록에는 저장된 정답 기준을 함께 표시합니다. 여러 실행을 고른 경우 기준이 다르거나 미기록인 실행이 있으면 평가 표본을 확인하라는 안내가 표시됩니다.

CLI에서도 같은 기능을 실행할 수 있습니다. 예를 들어 기본 피처 조합의 2024년 1월로 학습하고 2월을 검증하려면 아래 명령을 실행합니다. `--drive-root "$drive"`를 사용하면 정각 재고와 10분 대여·반납을 공유 Drive에서 읽고 완료된 결과를 공유합니다. 로컬 입력을 쓰려면 월별 Parquet이 있는 `--inventory-dir`과 `--rental-dir`를 지정합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02
```

#### LightGBM 학습 설정

학습 CLI와 Prefect의 새 워크플로우에 `--settings lightgbm.json`을 붙이면 파일의 설정을 네 회귀 모델에 공통 적용합니다. 생략한 값은 기본 설정을 사용합니다. 기본 손실함수는 절대오차(`regression_l1`), 반복 횟수는 120회, 시드는 42입니다. 아래 파일은 Huber 손실함수로 200회 학습하는 예입니다.

```json
{
  "objective": "huber",
  "alpha": 0.9,
  "learning_rate": 0.05,
  "rounds": 200,
  "seed": 42,
  "num_threads": 4
}
```

손실함수는 `regression_l1`(절대오차), `regression`(제곱오차), `poisson`, `huber` 중에서 선택합니다. 기존 `--rounds`도 사용할 수 있습니다. 파일과 명령줄에 반복 횟수를 모두 지정하면 두 값이 같아야 합니다. 지원하는 파라미터와 범위는 [LightGBM 설정 정의](src/ai_backend/training/lightgbm_settings.py)에서 확인할 수 있습니다.

학습 후 `manifest.json`의 `training_settings`와 MLflow의 **Parameters**에서 기본값을 포함한 적용값을 확인합니다. 사용한 LightGBM 버전도 함께 기록합니다. Prefect의 **이어 실행**은 저장한 설정을 사용합니다. 설정을 바꿔 비교하려면 새 워크플로우를 시작합니다.

#### XGBoost로 학습하기

학습 CLI와 Prefect CLI에서 `--algorithm xgboost`를 지정합니다. 같은 월별 Parquet과 타깃별 유효 행을 사용합니다. 아래 명령은 1월로 네 모델을 학습하고 2월 실적으로 검증합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm xgboost --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02
```

기본값은 CPU 히스토그램 방식과 제곱오차입니다. `--settings xgboost.json`로 절대오차·Pseudo-Huber·Poisson 손실함수, 학습률, 반복 횟수 등을 선택할 수 있습니다. 가능한 값은 [XGBoost 설정 정의](src/ai_backend/training/xgboost_settings.py)에 있습니다.

범주 사전은 학습 월에서만 만듭니다. 검증 월에 새로 나타난 대여소나 공휴일 이름은 결측 범주로 예측합니다. `--drive-root "$drive"`를 추가하면 UBJ 모델 4개, 피처 순서·범주 사전·학습 설정, 검증 결과와 MLflow 기록이 공유 Drive의 `models/xgboost/run-*/`에 게시됩니다. **성능 검증** 탭에서 같은 모델을 다시 열 수 있습니다.

#### CatBoost로 학습하기

학습 CLI와 Prefect CLI에서 `--algorithm catboost`를 지정합니다. 같은 피처 조합과 학습·검증 월로 네 알고리즘을 비교할 수 있습니다. 다음은 기본 피처로 네 타깃을 학습·검증하고 공유 Drive에 게시하는 예입니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm catboost --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02 --drive-root "$drive"
```

기본값은 CPU 학습과 RMSE 손실입니다. `--settings catboost.json`로 손실함수(RMSE·MAE·Poisson·Huber), 학습률, 트리 깊이, 반복 횟수와 부트스트랩 방식을 지정할 수 있습니다. Bayesian 방식에서는 `bagging_temperature`로 표본 가중치의 변동을, Bernoulli 방식에서는 `subsample`로 표본 추출 비율을 조정합니다. [설정 정의](src/ai_backend/training/catboost_settings.py)

대여소 번호·요일·공휴일 이름 등 범주형 값은 문자열로 처리합니다. 결측값에 쓰는 문자열과 값 변환 규칙을 `manifest.json`에 기록해 재검증 때 복원합니다. **성능 검증** 탭에서 공유 Drive의 `models/catboost/run-*/`에 저장한 CBM 모델 4개를 다시 평가할 수 있습니다.

**메모리와 중단 후 재개.** CatBoost는 타깃마다 별도 CPU 프로세스에서 학습하고 종료한 뒤 다음 타깃을 시작합니다. 한 타깃의 전체 학습 Pool은 여전히 메모리에 들어가야 합니다. 웹·CLI·Prefect에서 최종 모델 학습이 중단되면 같은 모델 저장 위치, 피처 조합, 학습·검증 월과 설정으로 다시 실행하세요. 월별 데이터를 다시 준비하고 체크섬을 확인한 뒤, 이미 완료한 타깃은 복원하고 중단된 타깃은 첫 반복부터 학습합니다. 완료된 실행을 다시 시작하면 네 모델을 새로 학습합니다.

기본 모델 폴더의 `.catboost/<조건 해시>/`에 복구용 CBM을 임시 보관하고 최종 실행 저장 후 정리합니다. `.catboost/<run_id>.jsonl`에는 타깃별 입력 내보내기, Pool 생성, 학습 반복, 작업 종료 시점의 메모리 표본을 남깁니다. `parent_rss_bytes`와 `worker_rss_bytes`는 각 프로세스의 실제 메모리 사용량(RSS), `available_bytes`는 당시 시스템 가용 메모리입니다. 표본 사이의 순간 최대치는 더 클 수 있습니다. Optuna도 타깃별 프로세스를 사용하며 탐색 재개 단위는 기존의 Trial입니다.

최종 CatBoost 학습 중 부모 프로세스가 3초마다 메모리를 관측합니다. 로컬 JSONL의 `phase`는 마지막으로 시작한 단계, `elapsed_s`는 해당 타깃의 경과 초, `worker_peak_sample_bytes`는 관측한 자식 RSS 최댓값입니다. 작업 프로세스가 비정상 종료되면 종료 코드와 마지막 관측값을 남기고, 학습 화면과 MLflow 실패 요약에서 타깃·단계·로그 위치를 확인할 수 있습니다. PC나 부모 프로세스 전체가 종료된 경우에는 JSONL에 이미 기록된 표본까지 확인할 수 있습니다.

**임시 디스크 선택.** 각 PC의 `.env`에 `MODUTA_SCRATCH_DIR=D:/moduta-temp`처럼 로컬 SSD 폴더를 지정하고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 시작합니다. 기본값은 OS 임시 폴더입니다. 학습 탭에서 경로와 여유 공간을 확인할 수 있습니다. 월별 학습셋 생성·검증 복사본·DuckDB 작업 파일·LightGBM·Random Forest 메모리맵·CatBoost TSV가 해당 경로를 사용합니다. 검증 원본 복사와 메모리맵은 필요한 바이트를 미리 검사하고, 크기가 입력에 따라 달라지는 TSV는 최종 학습 JSONL에 생성 전후의 여유 바이트와 실제 파일 크기를 기록합니다. 정상 종료와 처리 가능한 예외 시 작업별 임시 폴더를 정리합니다. 결과 게시용 임시 파일은 원자적 이동을 위해 목적지 옆에 만듭니다.

**동시 실행.** 같은 PC·OS 계정에서는 데이터셋 생성, 학습, 튜닝, 재검증, 통합 워크플로우 중 하나를 실행할 수 있습니다. 다른 브라우저 창이나 CLI에서 동시에 요청하면 데이터 준비 전에 사용 중임을 알립니다. 워크플로우 안에서 시작한 생성·튜닝·학습은 같은 작업으로 이어집니다. Windows 잠금 위치는 `%LOCALAPPDATA%/MoDuTa/training-platform.lock`입니다. 실행이 끝나거나 프로세스가 종료되면 OS가 잠금을 해제하므로 파일을 수동으로 지울 필요가 없습니다.

#### Random Forest로 학습하기

**학습** 또는 **워크플로우** 탭에서 **Random Forest**를 고릅니다. CLI의 알고리즘 ID는 `random_forest`입니다. 다른 모델과 같은 월별 학습셋을 사용합니다. 비교할 때는 피처 조합, 학습·검증 월, 선택 지표를 맞춥니다.

다음 명령은 Drive 학습셋에서 대여·반납 모델 4개를 순서대로 학습하고 결과를 공유합니다. 로컬 학습셋을 사용할 때는 `--dataset-dir`을 생략합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm random_forest --dataset-dir "$drive\training_sets" --profile features-holidays-weather-precipitation-events --train-months 2022-01 --validation-start 2022-02 --validation-end 2022-02 --drive-root "$drive"
```

대여소 번호 등 문자열은 학습 월에서 만든 정수 코드로 변환합니다. 처음 보는 문자열과 결측은 `NaN`으로 처리합니다. 트리는 코드를 수치로 비교하므로 코드 순서가 분할에 영향을 줄 수 있습니다. **성능 검증** 탭에서 `models/random_forest/run-*/`의 공유 모델을 선택하면 학습 시점의 피처 순서와 범주 코드를 복원합니다. 팀에서 생성한 `.skops` 파일과 manifest를 함께 사용하고, `uv sync --locked`로 학습 PC와 scikit-learn 버전을 맞춥니다.

| [설정](src/ai_backend/training/random_forest_settings.py) | 기본값 | Optuna 기본 탐색 범위 |
| --- | ---: | ---: |
| 모델별 트리 수 `rounds` (`n_estimators`) | 100 | 50~300 |
| 최대 깊이 `max_depth` | 12 | 6~16 |
| 잎 노드 최소 표본 `min_samples_leaf` | 30 | 5~100 |
| 분할 후보 피처 비율 `max_features` | 0.7 | 0.3~1.0 |
| 트리마다 복원 추출할 행 비율 `max_samples` | 0.2 | 0.05~0.5 |

기본 손실은 `squared_error`이고 `absolute_error`도 선택할 수 있습니다. 복원 추출은 항상 켜져 있으며 난수 시드는 42, 동시 작업 수 `n_jobs`는 2가 기본입니다. 메모리가 부족하면 `n_jobs`를 1로 낮추고 짧은 기간부터 확인하세요. `max_samples`는 트리별 추출량만 조절합니다. 전체 학습 입력은 여전히 필요합니다.

##### 메모리와 저장 모델 재검증

[측정 스크립트](scripts/benchmark_random_forest.py)는 학습셋을 읽어 임시 폴더에서 학습·검증·저장 후 모델을 다시 불러옵니다. 네 타깃 모두 검증 표본 수와 MAE·MSE·RMSE가 일치해야 결과 JSON을 출력합니다. 진행 상황은 표준 오류로 출력합니다. 측정용 모델과 MLflow 기록은 종료할 때 정리하며 Drive에 게시하지 않습니다.

```powershell
$env:MODUTA_DUCKDB_MEMORY_LIMIT = '1GB'
$profileId = 'features-holidays-weather-precipitation-events'
uv run --locked python scripts/benchmark_random_forest.py --profile $profileId --train-months 2022-01 --validation-month 2022-02
$months = 1..12 | ForEach-Object { '2022-{0:D2}' -f $_ }
uv run --locked python scripts/benchmark_random_forest.py --profile $profileId --train-months $months --validation-month 2023-01 --rounds 4
```

서울 로컬 학습셋의 피처 14개로 측정한 예입니다. Windows RAM 16GB, Python 3.13, scikit-learn 1.9.1, DuckDB 제한 1GB에서 실행했습니다. 학습 시간에는 데이터 준비, 검증과 모델 저장이 포함됩니다.

| 학습 → 검증 | 모델당 트리 | 모델당 학습 행(앞 30분 / 뒤 30분) | 프로세스 최대 작업 집합 | 학습 / 재검증 | 모델 4개 합계 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022년 1월 → 2월 | 100 | 355,776 / 355,774 | 556.4 MiB | 41.86초 / 8.11초 | 50.5 MiB |
| 2022년 전체 → 2023년 1월 | 4 | 15,197,305 / 15,197,371 | 1.89 GiB | 129.25초 / 3.61초 | 9.7 MiB |

연간 실험은 입력 규모를 확인하려고 트리 수를 줄였습니다. 1년 전체에 기본 트리 100개를 적용하거나 여러 해를 합친 경우의 최대 메모리는 측정하지 않았습니다. 단계별 RSS는 0.1초 간격의 관측값이고 표의 최대 작업 집합은 Windows가 기록한 프로세스 전체 최댓값입니다.

임시 디스크에는 타깃 하나당 `유효 학습 행 수 × (4 × 피처 수 + 8)`바이트의 메모리맵을 만듭니다. 연간 예시에서 약 928 MiB입니다. 월별 중간 파일, 검증 사본, DuckDB 임시 파일, 모델을 위한 공간도 따로 확보하세요.

### 학습 관리 업데이트 계획

팀원은 각자 PC에서 NiceGUI를 실행하고 공유 Drive에서 같은 모델과 평가 결과를 조회합니다. 월별 학습셋 생성, 선택한 알고리즘으로 모델 학습, 저장 모델 재검증과 실행자 필터를 지원합니다. **워크플로우** 탭에서 이 과정을 한 번에 실행할 수 있습니다.

| 적용 순서 | 화면과 기능 | 팀원이 확인할 내용 |
| --- | --- | --- |
| 1. 실행 기록 공유 · 구현 | 로컬 MLflow에 학습과 재검증을 기록하고 실행별로 Drive에 게시합니다. | 실행자 필터와 모델 버전으로 각 PC에서 만든 기록을 찾아볼 수 있습니다. |
| 2. Drive 카탈로그와 학습셋 품질 · 구현 | 공유 Drive에서 데이터 파일을 찾고, 등록된 피처와 준비된 S-DoT 월을 학습셋 생성에 연결합니다. | 월별 학습셋 ID와 입력 체크섬, Git 커밋, 피처 결측률, 정답별 확보율을 확인합니다. 학습 실행에도 같은 학습셋 ID를 기록합니다. |
| 3. 기준 모델 비교 · 구현 | 성능 검증 탭에서 현재 재고 유지, 평소 이용량, 모델 C를 비교합니다. | 동일한 대여소·정각에서 MAE, RMSE, 개선율과 표본 수를 확인합니다. |
| 4. 워크플로우 · 구현 | Prefect로 정제 → 월별 학습셋 생성·품질 확인 → 선택한 월로 학습 → 저장 결과 검증·공유를 실행합니다. | 단계별 상태·소요 시간·오류를 확인하고 실패 원인을 해결한 뒤 **이어 실행**으로 완료된 산출물을 재사용합니다. |

실행자와 모두타 모델 버전은 MLflow의 `moduta.operator_id`와 `moduta.run_id` 태그에 기록합니다. `run.json`과 `artifacts/` 구성은 [MLflow 실행 내보내기 형식](https://github.com/mlflow/mlflow-export-import/blob/master/README_export_format.md)을 따릅니다.

#### Optuna로 모델 C 공통 설정 탐색

**학습 → 모델 설정 → Optuna 자동 튜닝**에서 알고리즘, 손실함수 후보, 파라미터별 탐색 범위와 Trial 수를 정합니다. **검증 기준**에서 MAE·MSE·RMSE 중 하나를 고르면 **실행 요약**에 탐색 설정과 예상 학습 횟수가 표시됩니다. **튜닝 시작**을 누르면 선택한 학습·검증 월로 로컬 Prefect 탐색을 시작합니다.

실행 화면에서 처리한 Trial 수, 남은 수, 현재 최고 점수, Trial별 점수와 누적 최저 점수를 확인할 수 있습니다. **추천 TOP 5**에서 Trial을 선택하면 해당 설정과 타깃별 검증 지표가 표시됩니다. **추천 설정 복사**는 선택한 Trial의 학습 설정과 튜닝 검증 월을 JSON으로 복사합니다. 파일로 저장해 같은 알고리즘의 학습 CLI에 `--settings`로 전달하면 해당 월이 모델에 기록되고, 독립 테스트는 모델 선택에 사용한 마지막 월 이후부터 가능합니다. 기존 하이퍼파라미터 전용 JSON도 사용할 수 있습니다. **학습 설정으로 불러오기**는 같은 값을 사용자 정의 폼에 채우고 해당 검증 지표를 선택합니다. 학습·검증 월은 화면에 선택한 기간을 유지합니다. 내용을 확인하고 **학습 시작**을 누르면 최종 모델 4개를 학습합니다.

페이지를 다시 열었을 때는 **튜닝 이력 → 저장된 Study → 결과 열기**로 진행 상황이나 완료 결과를 조회합니다. 남은 Trial이 있는 로컬 Study는 **이어 실행**을 누르면 저장된 데이터 버전·기간·탐색 설정·시간 제한으로 남은 횟수만 실행합니다. 예를 들어 목표 20개 중 5개를 마쳤다면 같은 Study에 15개를 이어 기록합니다. **튜닝 시작**은 새 Study를 생성합니다. 기본 폴더는 `data/optuna`입니다. CLI에서 다른 저장 폴더를 사용했다면 대시보드 실행 시 `--tuning-dir <폴더>`를 지정합니다.

기존 월별 학습셋에서 알고리즘 하나를 선택하고 네 대여·반납 모델에 함께 적용할 설정을 찾습니다. 학습·검증 월을 한 번 준비해 모든 Trial이 동일한 피처, 정답, 범주 사전을 사용합니다. 3 Trial의 탐색 비용은 최대 12회 학습입니다. 추천 설정으로 최종 번들을 만들 때 4회를 별도로 학습합니다.

아래는 로컬 학습셋에 `features-base`의 2024년 1~3월이 있을 때 1~2월로 학습하고 3월 MSE로 순위를 매기는 PowerShell 예시입니다. `--dataset-dir`에는 공유 Drive의 `training_sets` 경로도 지정할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.training.tune_model_c `
  --dataset-dir data/training_sets --profile features-base `
  --train-months 2024-01 2024-02 --validation-start 2024-03 --validation-end 2024-03 `
  --study-name seoul-mse --algorithm lightgbm --selection-metric mse --trials 3 --seed 42 |
  Set-Content -Encoding utf8 -LiteralPath data/tuning-result.json
```

진행 상황은 터미널의 표준 오류에, 완료 결과는 표준 출력의 JSON에 나옵니다. `ranking`은 선택 지표에 따라 타깃별 점수 4개의 평균이 작은 순서입니다. `trials`에는 Trial 번호, 상태, 실제 적용 설정, 월별·전체 지표, 표본 수와 실패 사유가 기록됩니다. 학습·검증에 사용한 월별 데이터의 SHA-256도 함께 저장됩니다. Prefect가 탐색을 실행하며, 각 Trial은 완료되는 즉시 이 PC의 `data/optuna/<Study 이름>/study.sqlite3`에 저장됩니다. `--storage-dir`로 로컬 저장 폴더를 바꿀 수 있습니다.

`--algorithm`은 `lightgbm`, `xgboost`, `catboost`, `random_forest`를 지원합니다. 기본 Sampler는 TPE이고 `--sampler random`으로 바꿀 수 있습니다. `--timeout-seconds`는 Optuna 탐색 시간에 적용됩니다. 이미 시작한 Trial은 네 타깃을 마저 평가하므로 종료 시각이 제한 시간을 넘을 수 있습니다. 최종 테스트 월은 **성능 검증 → 독립 테스트**에서 사용합니다.

같은 Study를 다른 터미널에서 조회하거나 중단 후 이어서 실행할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.training.tune_model_c --show-study seoul-mse
uv run --locked python -m ai_backend.training.tune_model_c --resume seoul-mse --trials 5
```

위 예시에서 3개가 이미 끝났다면 2개를 추가로 실행합니다. `--trials`를 생략하면 기존 목표를 채웁니다. `--timeout-seconds`를 생략하면 마지막으로 저장한 시간 제한을 이번 탐색에 다시 적용합니다. 예를 들어 60초로 시작하면 재개한 탐색에도 60초가 주어집니다. 재개할 때 120초를 지정하면 이후 재개에도 120초가 적용됩니다. 저장된 제한이 없으면 시간 제한 없이 진행합니다. 별도 학습셋 폴더나 Study 저장 폴더를 사용했다면 재개할 때도 `--dataset-dir`, `--storage-dir`를 지정합니다. 조회 결과의 `status`, `trial_counts`, `remaining_trials`로 진행 상황을 확인합니다. 시간 제한으로 일부만 끝난 상태는 `PARTIAL`입니다. 강제 종료로 실행 중이던 Trial은 다음 재개에서 중단으로 기록하고 남은 목표를 채웁니다. 평가에 실패한 후보는 시도 횟수에 포함합니다.

재개 시 학습·검증 데이터의 체크섬, 기간, 알고리즘, 탐색 범위와 평가 지표를 대조합니다. 조건이 바뀌면 새 Study 이름으로 시작합니다. 한 Study에는 한 번에 한 실행이 기록합니다. SQLite는 각 PC의 로컬 디스크에 두고, 학습셋은 기존 Drive 경로에서도 읽을 수 있습니다.

MLflow의 `moduta-model-c` 실험에서 Study는 부모 실행, 각 Trial은 자식 실행으로 표시됩니다. Trial별 적용 설정, 타깃별 검증 점수와 표본 수를 확인할 수 있습니다. 같은 Study를 재개하면 같은 부모 아래 이력을 이어 기록합니다. 저장 위치는 `MODUTA_MLFLOW_DIR` 또는 `--tracking-dir`로 지정하며, `--no-mlflow`로 로컬 Study만 기록할 수도 있습니다.

월별 통합 명령 `python -m ai_backend.flows.training_pipeline`에는 `--tune-trials 3`을 추가합니다. 월별 학습셋 품질 확인·공유가 끝나면 해당 버전으로 튜닝하고, 1위 Trial의 설정으로 네 모델을 다시 학습하여 검증·게시합니다. 사용자 탐색 범위는 `--tune-space <JSON 파일>`로 전달합니다. 이 경로의 Study는 해당 워크플로우 폴더의 `studies/` 아래에 저장하며, 기존 `--resume <워크플로우 ID>`로 재개합니다. 일반 학습은 기존 옵션으로 실행합니다.

`--space`에 UTF-8 JSON 파일을 주면 손실함수 후보, 고정값, 탐색 범위를 지정할 수 있습니다. 아래는 LightGBM 예시입니다. `ranges`를 지정하면 거기에 적은 수치 항목만 탐색하고, 생략하면 알고리즘 스키마의 기본 탐색 범위를 사용합니다.

```json
{
  "objectives": ["mae", "poisson"],
  "ranges": {
    "rounds": [20, 60],
    "learning_rate": {"low": 0.02, "high": 0.1, "log": true}
  },
  "fixed_settings": {"num_threads": 2}
}
```

#### 두 PC에서 튜닝 결과 공유와 기본 설정 비교

1. **PC A에서 Study 공유.** 학습 탭에서 완료한 Optuna Study를 열고 **완료 Study를 Drive에 공유**를 누릅니다. 공유본에는 학습·검증 월, 데이터 버전, 각 Trial의 설정·지표와 순위가 들어갑니다. 로컬 SQLite는 실행과 재개에 사용합니다.
2. **PC B에서 추천 설정 불러오기.** 같은 팀 Drive에 연결하고 학습 탭의 Optuna 모드에서 **공유 Drive Study → 공유 결과 열기**를 누릅니다. 추천 TOP 5에서 Trial을 고르고 **학습 설정으로 불러오기**를 누릅니다. 현재 선택이 다르면 **Study의 데이터·기간·지표 선택**으로 원래 피처 조합과 월을 적용할 수 있습니다. 두 PC에는 같은 월별 학습셋이 필요합니다.
3. **최종 모델 학습.** 원래 조건에서 재학습하면 실제 학습셋의 SHA-256을 대조하고 최종 모델에 Study와 Trial 출처를 기록합니다. 완료된 Study에서 선택한 추천 모델은 로컬 실행 폴더에 당시의 설정·Trial 결과를 `source_study.json`으로 함께 저장합니다. 최초 Drive 게시가 실패해도 `run_history publish`로 같은 모델과 Study 버전을 다시 게시할 수 있습니다. 부분 완료(`PARTIAL`) Study에서 선택한 모델은 로컬에서 확인할 수 있으며, Drive에 공유하려면 Study 완료 후 해당 Trial로 다시 학습합니다. 기존 공유본은 내용을 대조하며, 원본을 게시하거나 확인하는 데 실패하면 모델은 로컬에 보관되고 화면에 공유 실패가 표시됩니다. 피처 조합, 기간, 지표 또는 설정을 바꿔 실행하면 사용자 정의 학습으로 기록되며, 설정을 고를 때 쓴 **튜닝 검증 월**은 모델과 MLflow에 별도로 남습니다. 예를 들어 3월로 고른 추천 설정을 1월 학습·2월 검증에 사용하면 3월 자료는 일반 재검증에 쓸 수 있고, 독립 테스트는 4월부터 가능합니다. **성능 검증**의 모델 상세에서 **Drive 원본 Study 열기**를 누르면 해당 버전과 Trial을 다시 확인할 수 있습니다.
4. **기본 설정 대비 개선율.** 같은 알고리즘의 **기본 설정**으로 원래 학습·검증 월을 학습해 비교할 모델을 준비합니다. **성능 검증 → 독립 테스트**에서 두 모델을 튜닝 검증 종료 이후 같은 월로 평가하고, **모델 비교**에서 두 독립 테스트 기록을 선택합니다. 기본 설정으로 학습한 사실과 원본 Trial을 확인할 수 있고 학습 데이터 버전과 평가 표본 등 비교 조건이 일치할 때 두 점수와 개선율을 표시합니다.

개선율은 `100 × (기본 설정 점수 − 튜닝 점수) / 기본 설정 점수`입니다. 예를 들어 네 타깃 평균 MAE가 2.0건에서 1.8건이 되면 **10% 개선**입니다. 음수는 오차 증가를 의미하고 기본 점수가 0이면 백분율을 산출할 수 없습니다. 이 계산에는 모델 비교에서 선택한 MAE·MSE·RMSE를 사용합니다. 실측 60분 재고와 두 재고 기준 모델의 비교는 기존 **재고** 평가에서 확인합니다.

이전 버전의 독립 테스트 기록은 비교에 필요한 학습 조건을 담고 있지 않을 수 있습니다. 모델에 기본 설정과 출처가 기록돼 있다면 같은 월로 다시 평가합니다. 학습 당시의 기본 설정도 기록되지 않은 모델은 같은 입력으로 새 기본 학습을 실행합니다.

CLI에서 기존 Study를 게시하려면 `uv run --locked python -m ai_backend.training.tune_model_c --show-study <Study이름> --storage-dir data/optuna --share-drive "<Drive 루트>"`를 실행합니다. 통합 Prefect 워크플로우는 완료한 Study도 지정한 Drive에 게시합니다. 게시가 실패하면 기존 워크플로우를 이어서 실행해 이미 선택한 Trial을 재사용합니다.

공유 경로는 `bike-ai/tuning_studies/<study_uuid>/<share_digest>/`입니다. `study.json`에 실행 요약과 순위를, `trials.json`에 Trial별 결과를 저장합니다. 같은 이름의 Study라도 UUID로 구분하고, 완료 후 Trial을 추가해 새 결과를 공유하면 다른 체크섬으로 보관합니다.

#### Prefect 워크플로우 실행

1. **데이터 목록·생성** 탭에서 Drive를 연결하고 **워크플로우** 탭을 엽니다.
2. 학습 월은 `2024-01, 2024-02`처럼 입력합니다. 검증 시작·종료 월과 추가 피처, 알고리즘을 선택합니다. **Optuna 탐색 후 추천 설정으로 학습**을 켜면 지정한 횟수(기본 5 Trial)만큼 탐색하고 추천 설정으로 네 모델을 다시 학습합니다. 설정을 확인하고 **워크플로우 실행**을 누릅니다.
3. **실행 기록**에서 월별 정제·학습셋 생성·품질 확인과 학습·검증의 상태, 소요 시간, 오류 및 Prefect 실행 ID를 봅니다.

**누락된 10분 집계와 선택한 S-DoT 정제**는 해당 월 결과가 비어 있을 때 Drive 원본으로 생성합니다. 대여·반납은 연도 폴더의 월별 CSV 또는 ZIP으로 처리하며, 직전 달 원본이 있으면 다음 달로 넘어간 반납을 포함합니다. S-DoT는 위치 기준판과 주간 관측을 사용합니다. 대여소 기준판, 선택한 날씨·교통·행사 등은 기존 경로에서 읽습니다. 실측 재고는 준비된 파일을 사용하며 관측이 있는 경우 기준 모델 지표를 계산합니다.

워크플로우 요청과 실행 기록은 각 PC의 `data/workflows/`에 저장합니다. 화면을 다시 열고 실패한 기록을 선택해 **이어 실행**을 누를 수 있습니다. 입력 체크섬과 품질 기록이 일치하는 학습셋, 같은 요청에서 완성된 모델은 재사용합니다. 월별 **학습셋 공유**는 품질 확인 직후 실행합니다. 학습 단계는 월별 학습셋을 한 번의 실행으로 학습하고 검증 점수를 계산합니다. 마지막 단계는 저장된 모델 4개, 검증 지표와 MLflow 완료 기록을 확인해 Drive에 게시합니다. 게시에서 실패했다면 완료된 모델로 이어서 게시합니다. 정제·월별 생성·품질 확인·게시에서 일시적인 파일 I/O 오류는 Prefect가 한 번 다시 시도합니다.

Prefect API가 설정돼 있으면 해당 서버에 실행을 기록합니다. API URL이 비어 있거나 설정된 로컬 포트에 서버가 꺼져 있으면 작업용 로컬 Prefect 서버를 자동으로 기동합니다. 고정 주소에서 Prefect 화면을 사용하려면 별도 터미널에서 `uv run --locked prefect server start`로 실행할 수 있습니다. [로컬 Prefect 서버 안내](https://docs.prefect.io/v3/how-to-guides/self-hosted/server-cli)

```powershell
uv run --locked python -m ai_backend.flows.training_pipeline --drive-root "$drive" --train-months 2024-01 2024-02 --validation-start 2024-03 --validation-end 2024-03
uv run --locked python -m ai_backend.flows.training_pipeline --resume "<워크플로우 ID>"
```

CLI에서 누락 정제를 실행하려면 `--prepare-missing`을 추가합니다. 웹과 CLI 모두 `--workflow-dir`로 실행 기록 폴더를 지정할 수 있습니다.

#### 평가 및 발표 기준

현재 0~30분·30~60분·0~60분 대여·반납량과 60분 실측 재고를 월별·전체로 평가합니다. 아래 기준 모델 비교는 `metrics.json`의 `inventory_comparison`과 로컬 MLflow에 기록합니다. [검증 코드](src/ai_backend/training/model_c_metrics.py)

| 평가 항목 | 비교 방법 |
| --- | --- |
| 대표 지표 | **60분 재고 MAE(대), 두 기준 대비 MAE 개선율, 공통 표본 수, 실측 확보율**을 표시합니다. 실측 확보율은 평가 월의 피처에 있는 대여소·정각 중 시작과 60분 뒤의 실측을 모두 확보한 비율입니다. 개선율은 `100 × (기준 MAE − 모델 MAE) / 기준 MAE`이며 기준 MAE가 0이면 산출 불가입니다. |
| 두 기준 모델 | ① 현재 재고 유지 ② 현재 재고에 평소 순반납량을 더합니다. 평소 순반납량은 검증 월 시작 전 56일에서 같은 대여소·요일·정각의 1시간 **반납량 − 대여량** 평균입니다. 10분 기록 여섯 칸이 있는 시간과, 해당 월의 집계 파일과 한 시간 전체의 운영·수집 근거가 있어 빈 칸을 0건으로 채울 수 있는 시간을 사용합니다. 세 방법은 양쪽 실측과 과거 평균을 확보한 동일 표본에서 비교하고 재고 하한은 0대입니다. |
| 상세 분석 | 60분 재고 RMSE와 평균 편향(예측 − 실측), 새벽(00~06시), 출근 시간대(07~10시), 퇴근 시간대(17~20시), 그 밖의 시간대별 MAE와 표본 수를 확인합니다. 시간대는 시작 시각을 포함하고 종료 시각을 제외합니다. |

웹은 Drive의 `processed/bike/seoul/inventory/`에서 실측을, `processed/bike/seoul/rental_10min/`에서 평소 이용량을 읽습니다. 과거 평균이 결측인 행도 양쪽 실측이 있으면 전체 실측 재고 지표에 포함합니다. 세 방법의 비교에는 평소 이용량이 확보된 공통 표본을 사용합니다.

`--drive-root`를 지정한 상태에서 공용 `processed/bike/seoul/rental_10min/`과 같은 상위 폴더에 있는 별도 추출본을 `--rental-dir`로 선택하면, 공용 `processed/bike/seoul/features/`의 운영·수집 근거는 제외합니다. 이 경우 빈 구간은 0건으로 채우지 않으며, 10분 집계 기록 여섯 칸이 모두 있는 시간만 과거 평균에 사용합니다. 이에 따라 기준 모델의 비교 표본 수와 지표가 달라질 수 있습니다.

추출본에 해당하는 운영·수집 근거를 적용하려면 아래처럼 별도 상위 폴더의 `features/`에 두 파일을 함께 두고 `--rental-dir "data/evaluation-extract/rental_10min"`을 지정합니다.

```text
data/evaluation-extract/
├── rental_10min/
│   └── YYYY-MM.parquet
└── features/
    ├── station_operation_intervals.parquet
    └── rental_collection_intervals.parquet
```

워크플로우 재개 시에는 월별 학습셋 생성에 사용한 정답 근거 파일의 체크섬도 비교합니다.

실측 재고 차트에서 **전체 실측 표본**과 **기준 비교 공통 표본**을 전환할 수 있습니다. 실측 재고 파일이 없는 경우에도 검증 피처에서 후보를 집계하므로 후보가 있으면 확보율은 0%로 표시됩니다.

과거 데이터는 시간순으로 나눠 모델 선택용 검증 기간과 최종 테스트 기간을 분리합니다. 실시간 평가에서는 예측을 먼저 저장하고 나중에 실측을 연결합니다. 정각 관측으로 확인할 수 있는 것은 해당 시점의 재고입니다. 30분 재고와 두 정각 사이에 발생한 고갈·포화는 더 촘촘한 실측이 있는 기간에서 평가합니다. 5단계 기준을 정한 뒤에는 Macro-F1과 매우 부족·매우 포화 각각의 정밀도·재현율을 기록합니다. 마일리지 지급 효과는 운영 중 제안·참여·재고 변화와 비교 대상을 확보한 뒤 평가합니다.

### 전국 자전거 원본의 지역별 이동

공유 Drive의 `bike-ai` 경로를 `$drive`에 지정합니다. 첫 명령은 이동할 파일 수와 경로, 수집 목록 변경 행 수를 보여줍니다. 두 번째 명령은 대전 원본을 `regions/daejeon/raw/bike/` 아래로 옮기고 `metadata/collection_manifest.csv`를 갱신합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon --apply
```

전국 API에 저장된 지역을 한꺼번에 처리하려면 `--region daejeon`을 `--all`로 바꿉니다. 이 범위에는 `raw/bike/nationwide/`의 지자체별 일별 이용량과 대여소 스냅샷이 들어갑니다. 이동이 중단되면 같은 `--apply` 명령으로 이어갑니다. 이동 기록과 수집 목록의 백업은 Drive의 `metadata/`에 저장됩니다.

이동 전에 등록한 서울 사용자 피처는 기존 ID로 계속 사용합니다. 기존 위치에 파일이 없으면 새 지역 경로를 읽습니다. 이미 만든 학습셋도 이동한 입력의 체크섬이 기존 기록과 일치하면 워크플로우에서 재사용할 수 있습니다.

### 지역별 보유 데이터와 피처 목록 공유

각 PC에서 같은 버전의 플랫폼을 받은 뒤 **데이터 목록 및 생성 → 목록 새로고침**을 누르면 `bike-ai/regions/<지역>/config/catalog.json`을 다시 읽습니다. 서울은 공유 파일이 없으면 패키지 기본값을 사용합니다. 파일이 있는 자료는 한글 이름으로 묶이고 **지역별 피처 묶음**에서 입력 표와 출력 열을 확인할 수 있습니다.

- `sources`의 각 ID에 한글 `name`, 한 행의 `description`, `kind`(원본·정제), Drive 상대 경로 패턴 목록 `patterns`를 지정합니다. 기존 ID의 이름을 바꿔도 그 ID를 참조하는 묶음은 유지됩니다.
- `groups`의 각 ID에 한글 `label`, 입력 표 ID 목록 `sources`, 출력 열 목록 `columns`를 지정합니다. 목록은 모든 지역에서 볼 수 있습니다. 내장 피처와 입출력이 일치하면 서울 생성 화면의 표시 이름도 바뀝니다. 새 수치 표를 월별 생성에 결합하려면 **사용자 피처 만들기**에서 키·이용 가능 시각·열을 지정하세요. 해당 실행 정의는 같은 지역의 `config/custom_features/`에 저장됩니다. 대전 월별 모델 학습은 기존 지원 범위를 따릅니다.
- 기존 팀 설정을 유지하면서 최초 파일을 만들려면 아래 명령을 사용합니다. 다른 지역에는 그 지역의 자료 등록 TOML을 지정합니다. 생성 이후에는 공유 JSON을 편집하며, 월별 학습셋 manifest에 생성 시점의 카탈로그 SHA-256이 기록됩니다.

```powershell
uv run --locked python -m ai_backend.features.drive_catalog --drive-root "$drive" --region seoul --source-config "src/ai_backend/config/datasets.toml"
```

**DEM 공유 범위**는 `dem.name`과 `dem.description`입니다. 원본, 좌표·고도값, 샘플 행, 파일 경로는 여기에 넣지 않습니다. DEM은 Git에서 제외된 로컬 데이터 경로에서 처리하고 Drive와 동기화되는 위치에 저장하지 않습니다.

- 학습셋을 게시할 때 입력 경로와 확장자(`.img`, `.dem`, `.dt0`~`.dt2`), 월별 manifest, 피처·정답 Parquet의 열과 메타데이터를 확인합니다.
- 학습·검증 월 중 하나라도 로컬 전용이면 모델 manifest와 Optuna Study에 `local_only: true`를 기록합니다. Study를 재개하거나 추천 설정을 복사해 다시 학습해도 이 제한이 유지됩니다.
- 재검증과 독립 테스트도 원본 모델 또는 평가 월이 로컬 전용이면 결과를 로컬에만 저장합니다. 평가 월의 manifest를 확인할 수 없는 경우에도 Drive 게시를 건너뜁니다.

### 데이터 정제 스크립트

아래 입출력 경로는 공유 Google Drive의 `bike-ai/`를 기준으로 합니다. 각 스크립트는 프로젝트 루트에서 `uv run python -m ai_backend.preprocessing.<모듈명> --help`로 실행 옵션을 확인할 수 있습니다. 로컬 처리에는 Git에서 제외되는 `data/`를 사용할 수 있습니다.

| 모듈 | 입력과 처리 | 출력 경로 |
| --- | --- | --- |
| `rental_10min` | `raw/bike/seoul/rental_history/`의 ZIP·CSV에서 대여와 반납을 발생 대여소·시각별로 집계합니다. `--january`로 전년 12월 대여분의 1월 반납을 반영할 수 있습니다. | `processed/bike/seoul/rental_10min/YYYY-MM.parquet` |
| `inventory_hourly` | `raw/bike/seoul/inventory_hourly/`의 ZIP·CSV에서 정각 실측 재고를 읽습니다. | `processed/bike/seoul/inventory/YYYY-MM.parquet` |
| `inventory_recent` | `raw/bike/seoul/inventory_recent/`의 날짜·정각별 서울시 API 응답(`.json.gz`)을 합칩니다. | `processed/bike/seoul/inventory_recent/station_inventory_recent.parquet` |
| `station_transit_map` | 대여소 좌표와 `raw/transit/seoul/`의 버스 정류장·지하철역 위치 기준판을 반경으로 연결합니다. | `processed/bike/seoul/features/station_transit_map/YYYY.parquet` |
| `transit_ridership_hourly` | `raw/transit/seoul/`에서 정류장·역별 시간 승하차를 정리합니다. 거리 매핑을 지정하면 대여소 주변 승하차도 합산합니다. | `processed/bike/seoul/features/transit_hourly/YYYY.parquet`, `station_transit_hourly/YYYY.parquet` |
| `station_event_map` | `raw/event/seoul/history/`의 문화행사 CSV와 대여소 좌표에서 행사 일정과 거리 매핑을 만듭니다. | `processed/bike/seoul/features/station_events/YYYY/`의 `event_schedule.parquet`, `station_event_venues.parquet` |
| `sdot` | `raw/population/seoul/sdot/`의 주간 관측 CSV, 센서 위치 XLSX와 대여소 위치 기준판을 연결합니다. | `processed/population/seoul/sdot/station_foot_traffic/YYYY-MM/`의 `features.parquet`, `manifest.json` |

교통 승하차 집계 반경은 매핑을 만들 때 지정한 후보 반경 이내여야 합니다. 후보 반경을 기록하지 않은 기존 매핑에서 집계 반경이 확인 가능한 최대 링크 거리를 넘으면 해당 연도 매핑을 다시 생성합니다. 정류장·역 실적과 대여소 주변 집계를 함께 게시하다 중단되면 같은 `--station-map`을 지정해 재실행합니다. 두 파일의 게시가 끝날 때까지 학습셋 생성은 해당 연도의 주변 집계를 사용 가능한 입력으로 표시하지 않습니다.

#### S-DoT 유동인구 피처

대상 월 시작 전에 공개된 센서 위치 기준판을 사용합니다. 그 공개일 다음 날 이후이면서 대상 월 시작 전 최대 56일의 관측 중, 등록 시각이 월 시작 전인 기록을 사용합니다. 주간 CSV의 공개일은 파일 기간 종료 후 8일로 추정합니다. 실제 파일별 공개일 확인 이력이 확보되면 이 기준을 재검토합니다. [서울시 S-DoT 유동인구 자료](https://data.seoul.go.kr/dataList/OA-15964/S/1/datasetView.do)

대여소 좌표 기준으로 기본 500m 안의 가장 가까운 센서를 고릅니다. 같은 요일·10분대의 평균 방문자 수와 집계에 사용한 관측 수를 저장합니다. 실제로 관측된 0은 보존하며 센서 연결 또는 관측 근거가 없으면 학습 피처는 `NULL`입니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.sdot --drive-root "$drive" --month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-12 --features population_sdot
```

첫 명령은 공유 Drive의 정제 경로에 월별 결과를 게시합니다. 로컬에 먼저 저장하려면 `--output-dir data/sdot`를 추가합니다. 별도 위치 기준판이 있으면 공개일을 확인한 뒤 `--locations-file`과 `--locations-published`를 지정합니다. 월 시작 전에 공개된 기준판이 확보된 월부터 처리할 수 있습니다.

워크플로우는 S-DoT 산출물과 공유 Drive에 있는 원본의 체크섬을 확인합니다. 정제 옵션을 켜면 파일이 누락됐거나 Drive 원본이 달라진 월을 다시 만듭니다. 기존 산출물에 체크섬 기록이나 Drive 내 기준판의 공개일이 빠진 경우에도 다시 정제합니다.

공유 Drive 밖의 `--locations-file`은 파일 체크섬 기록과 자동 변경 감지 대상에서 제외합니다. 외부 파일의 내용이 바뀌어도 기존 S-DoT 결과가 재사용될 수 있습니다. 외부 기준판을 바꿨거나 해당 월의 결과를 복구해야 하면 실제 파일 경로와 공개일로 `--locations-file`, `--locations-published`, `--refresh`를 지정해 직접 다시 정제합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.sdot --drive-root "$drive" --month 2025-12 `
  --locations-file "C:\data\sdot\locations.xlsx" --locations-published 2025-10-01 --refresh
```

월별 학습셋 생성은 갱신이 진행 중이거나 피처 파일의 체크섬이 정제 기록과 다르면 중단됩니다. S-DoT가 바뀐 경우 기존 학습셋의 버전은 보존되며, 새 입력으로 학습하려면 새 학습셋 출력 경로를 사용합니다.

#### 연말 반납 보정

`--january`는 전년도 12월과 지정한 해 1월의 원본 CSV 두 개로 1월 집계를 다시 만듭니다. 12월 대여분의 1월 반납은 실제 반납 대여소와 10분 구간에 들어갑니다. 원본에서 다시 계산하므로 같은 명령을 재실행해도 반납이 중복 집계되지 않습니다. 기존 1월 파일을 교체하려면 `--overwrite`를 지정합니다.

PowerShell에서 `$drive`에 공유 Drive의 `bike-ai` 경로를 지정합니다. 아래 예시의 `$year`를 `2023`, `2024`, `2025`로 바꿔 실행하면 각각 2022년, 2023년, 2024년 12월 대여분의 반납을 반영합니다.

```powershell
$year = 2023
$raw = "$drive/raw/bike/seoul/rental_history"
uv run python -m ai_backend.preprocessing.rental_10min `
  "$raw/$($year - 1)" "$raw/$year" `
  --january $year --output-dir "$drive/processed/bike/seoul/rental_10min" --overwrite
```

Drive 원본 읽기 오류가 나면 해당 두 달의 CSV를 로컬에 저장한 뒤 ZIP 폴더 대신 CSV 경로 두 개를 입력합니다. 월을 찾는 데 사용하는 원본 파일명 끝의 `YYMM` 표기를 유지합니다.

#### 정각 재고 정제 예시

PowerShell에서 `$drive`에 공유 Drive의 `bike-ai` 경로를 지정한 뒤 실행합니다. 분기 ZIP 하나를 입력해 해당 기간만 처리할 수도 있습니다.

```powershell
uv run python -m ai_backend.preprocessing.inventory_hourly "$drive/raw/bike/seoul/inventory_hourly/2022" --year 2022 --output-dir "$drive/processed/bike/seoul/inventory"
```

출력은 `station_no`, `observed_at_kst`, `stock_count`를 담습니다. 같은 대여소·시각의 값이 같으면 한 행으로 합치고, 값이 충돌하는 키는 로그에 표시하고 제외합니다. 관측된 0대는 그대로 보존합니다. 기존 월 파일을 교체할 때는 `--overwrite`를 사용합니다.

#### 최근 7일 재고 API 응답 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.inventory_recent `
  "$drive/raw/bike/seoul/inventory_recent" `
  --output-dir "$drive/processed/bike/seoul/inventory_recent"
```

정각별 API 응답 페이지를 직접 읽어 `station_no`, `observed_at_kst`, `stock_count`를 하나의 Parquet으로 저장합니다. 대여소 번호는 API 응답의 대여소명 앞에서 가져옵니다. 동일한 관측의 중복은 한 행으로 합치고, 값이 충돌하면 저장을 중단합니다. 입력을 갱신해 기존 결과를 교체하려면 `--overwrite`를 사용합니다. `observed_at_kst`는 재고 관측 시각입니다. 과거 학습 피처로 사용할 때는 예측 시각에 해당 재고를 확인할 수 있었는지 확인합니다.

### 10분 이용량과 학습 정답

`ai_backend.features.rental_windows`는 월별 10분 집계와 아래 두 Parquet을 읽어 결과를 월별로 저장합니다. 실행 전에 실제 운영·수집 기록을 근거로 두 파일을 준비하고 명령의 예시 경로를 실제 경로로 바꿉니다. 입력 시각은 KST이며 `start_kst`는 포함하고 `end_kst`는 제외합니다.

| 입력 | 열 | 한 행의 의미 |
| --- | --- | --- |
| 운영 확인 구간 | `station_no`, `start_kst`, `end_kst` | 대여소 한 곳에서 연속으로 운영이 확인된 구간 |
| 수집 확인 구간 | `start_kst`, `end_kst` | 대여·반납 원본이 전체 대여소를 대상으로 수집됐다고 확인된 구간 |

두 근거가 10분 구간 전체를 덮고 해당 월의 집계 파일도 있을 때, 집계에 행이 없는 곳은 대여·반납 0건으로 채웁니다. 근거가 하나라도 빠진 구간은 `NULL`입니다. 월말 정답에는 다음 달 첫 50분의 자료가 포함될 수 있습니다.

공유 Drive의 대여소 기준일 스냅샷과 ZIP 수집 매니페스트는 각각 대여소 설치·기준일 정보와 파일 다운로드 상태를 확인하는 자료입니다. 10분 단위 운영 상태와 원본 거래 수집 범위는 별도의 근거가 필요합니다.

```powershell
uv run python -m ai_backend.features.rental_windows `
  "$drive/processed/bike/seoul/rental_10min" `
  --operations "data/station_operation_intervals.parquet" `
  --coverage "data/rental_collection_intervals.parquet" `
  --month 2023-01 --history-from 2022-11 `
  --output-dir "data/rental_windows"
```

결과의 `target_*`는 기준 시각부터 0~30분, 30~60분, 0~60분 구간의 대여·반납 건수입니다. 구간을 이루는 10분 실적 중 하나라도 결측이면 해당 정답도 `NULL`입니다. `avg_*`는 `--history-from`부터 기준 시각 직전까지 같은 대여소·요일·10분 시작 시각의 평균입니다. 평균에서 0은 포함하고 `NULL`은 제외합니다. 예측 입력에는 과거 `avg_*`를 사용하고, 같은 행의 `rental_count`와 `return_count`는 기준 시각 이후 첫 10분의 실적 확인에 사용합니다.

팀 공용 학습셋은 공유 Drive의 `training_sets/`에 저장합니다. GUI의 `--output-dir`는 로컬 출력 기본 경로를 바꿉니다. 교통 자료의 제공 범위와 누락 기간은 Drive의 `raw/transit/seoul/metadata/`에서 확인합니다.

## 서울 시뮬레이션 사용법

대시보드에서 서울과 공유 Drive를 선택하고 **시뮬레이션**을 엽니다. **하루 재생**에서 날짜를 불러오면 실제 대여·반납 시각과 두 대여소 좌표를 지도에 표시합니다. 재생·일시정지, 시간 슬라이더와 재생 간격을 사용할 수 있습니다. 이동 표시는 출발지와 도착지를 잇는 직선 보간입니다.

기본 **생활 지도**는 도로명, 녹지와 주요 지명을 확대 수준에 맞춰 표시합니다. 대여소 마커는 기준판의 위도·경도에 고정되며, 재생 중에는 대여·반납 활동에 따라 색이 바뀝니다. 생활 지도는 인터넷을 사용하며 로컬 개발 주소(`localhost`, `127.0.0.1`)에서는 키 없이 실행할 수 있습니다. 다른 도메인에 배포할 때는 Stadia Maps 인증을 설정합니다. [배경지도 스타일](https://docs.stadiamaps.com/map-styles/alidade-smooth/) · [서비스 인증](https://docs.stadiamaps.com/authentication/)

서울 전체 보기에서는 대여소를 작은 점으로 표시합니다. 동네 단위로 확대하면 모두타 앱 로고색 핀이 나타나며, 최근 5분간 대여가 더 많으면 살구색 **−**, 반납이 더 많으면 민트색 **+**, 두 건수가 같으면 청록색 **=**로 표시합니다. 파란 점은 이동 중인 자전거의 추정 위치입니다.

**추정 이동 경로**를 켜면 재생 시각에 운행 중인 자전거의 대여소와 반납소가 파란 점선으로 연결됩니다. 두 대여소가 같은 운행은 점만 표시합니다. 경로는 기본으로 꺼져 있으며 **이동 자전거 표시**와 독립적으로 전환할 수 있습니다.

지도 오른쪽 위에서 배경을 바꿀 수 있습니다. **간략 지도**는 서울 25개 구 경계·구 이름과 한강을 표시합니다. **주요 도로 지도**는 같은 배경에 고속도로와 간선도로(OSM의 `motorway`, `trunk`, `primary`)를 더합니다. 두 배경은 로컬 파일을 사용합니다. 골목과 상호명까지 보려면 **상세 지도**를 선택합니다. 상세 지도 타일은 인터넷 연결이 필요합니다. 구 경계는 통계청 2013년 자료이고, 도로는 OpenFreeMap의 2026년 11월 자료입니다. 두 자료 모두 재생일과 관계없이 위치 안내에 사용합니다. [자치구 경계](https://github.com/southkorea/seoul-maps) · [한강 중심선](https://www.openstreetmap.org/way/378066781) · [주요 도로 출처](https://openfreemap.org/)

지도는 서울 경계 안을 보여줍니다. **지도 전체화면**으로 지도와 재생 도구를 크게 보고 Esc로 돌아올 수 있습니다. **서울 전체 보기**로 처음 지도 범위로 돌아가고, **이동 자전거 표시**를 끄면 대여소만 볼 수 있습니다. 대여소 좌표는 선택한 날짜까지 사용 가능한 가장 최근 월별 기준판에서 가져옵니다. 게시일 다음 날부터 적용하며, 재생일 옆에 기준월과 게시일을 표시합니다. 기준판 사이에 개설·이전·폐쇄된 위치는 다음 기준판에 반영됩니다. 경계는 [OpenStreetMap 서울특별시 경계](https://www.openstreetmap.org/relation/2297418)를 단순화한 것으로 [ODbL](https://www.openstreetmap.org/copyright)을 따릅니다.

**기간 비교**는 시작일 00시 실측 재고와 당시 공개된 대여소 기준판을 기준으로 두 시나리오를 실행합니다. 종료일을 포함하며, 재고와 진행 중인 운행은 다음 날로 이어집니다. 고정 지급은 원래 반납하면 15대 이상이 되는 대여소에서 반경 내 가장 가까운 2대 이하 대여소로 우회를 제안합니다. 수락률·반경·지급액을 설정할 수 있습니다. 거리와 시속 10km로 추가 시간을 추정하고 우회 반납이 완료될 때 포인트를 지급합니다.

부족·과잉은 고정 재고 기준의 대여소·분입니다. 미충족 대여는 기록된 요청 중 모의 재고가 0인 건수입니다. 두 지표와 정책 효과는 시뮬레이션 추정치입니다. 무정책 MAE는 시작 시점을 제외한 정각 실측 공통 표본으로 계산합니다. 시작 재고가 없는 대여소는 평가 대상에서 제외하고, 평가 영역 밖에서 들어온 반납은 외부 유입으로 반영합니다. 운영자 재배치와 실제 마일리지 참여 데이터는 사용하지 않습니다.

연도별 원본 ZIP 또는 월별 CSV와 기존 정각 재고 Parquet을 읽습니다. 조회 월과 인접한 전·후월 원본이 있으면 필요한 열을 로컬 `data/simulation_cache/`에 캐시합니다. 월을 넘긴 운행이 양쪽에 수록되면 대여 시작월의 운행 ID를 사용하고, 반납월에만 수록된 운행도 대여일과 반납일에 반영합니다. 두 파일의 대여·반납 시각과 대여소 번호를 대조하고 자전거 번호가 있으면 함께 확인합니다. 번호가 없는 행은 같은 조건의 운행을 한 건씩 대응시킵니다. 첫 조회에서는 자전거 번호가 포함된 새 버전 캐시를 생성합니다.

정책 비교 후 **정책 재생 열기**에서 날짜와 정책을 선택합니다. 정책 지도는 비교에 사용한 운행 캐시와 대여소 기준판으로 재생합니다. 비교 뒤 Drive 원본이 바뀌어도 같은 결과를 볼 수 있습니다. 해당 캐시를 삭제했다면 정책 비교를 다시 실행하세요.

정책 지도의 대여·반납 건수에는 모의 재고에 반영된 이벤트만 포함됩니다. 평가 영역 밖에서 안으로 들어오면 반납만, 안에서 밖으로 나가면 대여만 셉니다. 한쪽 좌표만 확인된 운행은 해당 대여소의 건수에 반영합니다. 보라색은 제안을 수락한 뒤의 우회 구간입니다. **당일 정책 제안**에서 운행별 원래 반납소, 제안 반납소, 추가 시간과 수락 여부를 확인할 수 있습니다.

**강화학습 포함**은 학습된 모델을 연결할 때 사용합니다. 대시보드를 실행하는 환경의 `MODUTA_RL_POLICY_FACTORY`에 신뢰하는 로컬 파이썬 모듈의 `모듈명:팩토리명`을 지정합니다. 인자 없는 팩토리는 비교 실행마다 모델을 한 번 로드하고, [ReturnObservation](src/ai_backend/simulation/return_policy.py)을 받아 제안할 후보 대여소 번호 또는 `None`을 반환하는 함수를 제공합니다. 관측에는 현재 재고, 인근 후보별 재고와 추가 이동 시간, 남은 제안 횟수와 예산이 포함됩니다. 모델을 연결하지 않은 환경에서는 무지급과 규칙 기반 정책을 비교합니다. 기본 한도는 정책별 하루 100건과 30,000P입니다. 수락 시 제안일 예산을 확보하고 우회 반납이 완료된 시점에 지급액을 집계합니다.

## 협업과 검증

이 변경의 기준은 [공통 협업 규칙 개정본](https://github.com/MoDuTa/.github/blob/0f73a1af1716771f4b8ea62055ce777ae361db1b/CONTRIBUTING.md)입니다

- 작업 브랜치 예시: `feat/rental`, `fix/12-return-status`. WBS 번호는 필수가 아닙니다
- PR 제목 예시: `feat: 대여 기능 추가`, `fix(auth): 만료 처리 수정`
- 작업 중 커밋 메시지는 강제 검사하지 않으며, Squash 최종 커밋에는 PR 제목을 사용합니다
- 이슈는 PR 본문에서 연결하고, WBS·Jira 링크는 필요한 경우 참고 정보로 적습니다

### 규칙 전환 순서

[공통 규칙 PR #1](https://github.com/MoDuTa/.github/pull/1)을 먼저 승인·머지한 다음 이 저장소의 전환 PR을 반영합니다

공통 문서가 아직 머지되지 않은 검토 단계에서도 위 개정본을 기준으로 합니다. 기존 공통 문서의 WBS 필수·대괄호 PR 제목·중간 커밋 형식 강제 안내 대신, 이 절의 새 규칙을 적용합니다. 전환 PR이 반영되지 않은 다른 브랜치의 검사는 자동으로 바뀌지 않습니다

## 서울·대전 실시간 원본 수집

GitHub Actions의 **실시간 재고 및 날씨 수집**에서 수동 실행할 항목을 고를 수 있습니다. 예약 실행은 기본 브랜치인 `develop`에 워크플로우가 반영된 뒤 시작합니다. 표준 라이브러리로 API를 조회하고 수집 전용 rclone 설정의 `gdrive` 원격과 지정한 폴더 ID로 업로드합니다.

| 실행 항목 | 한국 시각의 실행 계획 | MoDuTa-Realtime 안의 상대 경로 |
| --- | --- | --- |
| inventory | 매시 03·13·23·33·43·53분 | `{seoul,daejeon}/inventory/YYYY-MM-DD/HHmm.json.gz` |
| weather | 매시 52분 | `weather/{observation,ultra_short_forecast}/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| forecast | 02·05·08·11·14·17·20·23시 22분 | `weather/short_forecast/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| daily | 매일 00:20 | `{seoul,daejeon}/station_info/YYYY-MM-DD.json.gz`, `seoul/hourly_inventory/YYYY-MM-DD/HH00.json.gz` |

- 서울 재고는 [따릉이 실시간 대여정보](https://data.seoul.go.kr/dataList/OA-15493/A/1/datasetView.do), 대전 재고는 [타슈 자체 Open API](https://bikeweb.tashu.or.kr/noticeDetail.do?seq=50)를 사용합니다. 대전 기준정보는 [전국 공영자전거 API](https://www.data.go.kr/data/15126639/openapi.do), 서울 기준정보는 해당 일자의 따릉이 재고 응답에 포함된 대여소 정보입니다. 타슈의 `parking_count`는 대여 가능 대수이며 수용량은 결측으로 둡니다.
- [서울 정각 이력](https://data.seoul.go.kr/dataList/OA-20447/A/1/datasetView.do)은 최근 7개 달력일에서 실행 시점보다 3시간 이상 지난 정각 중 누락된 파일을 수집합니다. 실시간 재고 파일명은 실제 실행 시각을 10분 단위로 내린 값입니다. 관측 지연을 확인할 때 원본 각 페이지의 `collected_at`을 사용합니다. 재고 차이를 실제 대여·반납 이벤트로 처리하지 않습니다.
- [기상청 실황·예보](https://www.data.go.kr/data/15084084/openapi.do)는 서울·대전 대여소 매핑의 `distinct_needed_cells.csv`에서 확인한 좌표를 [격자 목록](src/ai_backend/collection/grids.csv)에 보관합니다. 두 지역에 같은 좌표가 있으면 한 번만 조회합니다. 발표 후 대기 시간은 실황 40분, 초단기예보 45분, 단기예보 15분입니다. 학습 입력은 예측 당시 수신한 회차를 사용하며, 예보 대상 시각과 발표 시각을 분리합니다.
- 필요한 저장소 Secrets는 `RCLONE_CONFIG`, `SEOUL_API_KEY`, `TASHU_API_KEY`, `DATA_GO_KR_API_KEY`입니다. 기상청 공공데이터포털 서비스와 전국 API는 `DATA_GO_KR_API_KEY`를 사용합니다. 기상청은 53격자 기준 하루 2,968호출(상품·격자당 1페이지, 재시도 제외)을 계획합니다. 서울시 원본은 제공 기관의 HTTP 8088 엔드포인트를 사용합니다.
- 원본 파일은 gzip JSON이며 최상위 `schema_version`, `run_started_at`, `pages`와 각 페이지의 `collected_at`, `response`를 보존합니다. 원격에 존재하는 단위는 건너뛰고 일부 단위가 실패하면 완성된 파일과 `metadata/failures/` 보고서를 게시한 뒤 워크플로우를 실패로 표시합니다. 수집 지연이나 누락은 Actions 이력과 실제 수신 시각으로 확인합니다.

로컬 실행 시 키를 환경 변수에 설정합니다. `--list-keys`로 API 호출 없이 대상 경로를 확인할 수 있습니다. 월별 변환은 원본 폴더와 출력 루트를 각각 지정합니다.

```powershell
uv run --locked python -m ai_backend.collection.realtime inventory --output data/realtime
uv run --locked python -m ai_backend.preprocessing.realtime_month data/realtime daejeon/inventory 2026-12 --output data/realtime_processed
```

재고 Parquet은 대여소·수신 시각별로 원천 ID, 학습용 대여소 번호, 재고 및 좌표를 저장합니다. 원천 관측 시각이 있는 서울 정각 이력에서만 `observed_at`을 채웁니다. 날씨 Parquet은 격자·발표 시각·대상 시각·요소별로 행을 만들고, 강수량 구간 같은 원문 값을 유지합니다. 문화행사·POI와 건별 실시간 대여·반납은 이번 수집 범위에서 제외합니다.

### 수집 실행 이력과 일일 재고 누락 확인

- 각 실행의 보고서는 `metadata/runs/<종류>/<시작일 KST>/<Actions 실행 ID>-<시도 번호>.json`에 보관합니다. 실행 예정·시작·종료 시각, 시작 지연(초), Drive 조회·수집·원본 업로드·일일 검사 결과와 수집 요약(계획·저장·건너뜀·실패)을 기록합니다. 원본 업로드 결과와 보고서 게시 단계는 Actions에서 각각 확인할 수 있습니다. Drive 게시 실패 시 작업 화면의 `collection-reports-…` 아티팩트에서 보고서를 30일 동안 확인할 수 있습니다.
- 예약 이벤트에 정확한 회차 시각이 있으면 그대로 사용합니다. cron만 전달되면 GitHub 실행 생성 시각 이전의 가장 가까운 예정 시각을 추정하고 `scheduled_at_source=estimated_from_run_created_at`으로 표시합니다. 이벤트 생성 자체가 한 주기 이상 늦으면 실제 예약 회차와 다를 수 있습니다. 수동 실행의 예정 시각·지연은 null입니다. 실행 시작은 러너의 첫 단계, 종료는 수집·원본 업로드·일일 검사 후 보고서를 작성하는 시점입니다.
- 일일 작업은 전날(KST) 서울과 대전의 00:00~23:50 재고 파일을 각각 144개와 대조합니다. `metadata/inventory_coverage/YYYY-MM-DD/<실행 ID>-<시도 번호>.json`에서 지역별 보유·누락 개수와 누락 구간 시작 시각을 확인합니다. 예를 들어 07:03 예정 작업이 07:14에 수집을 시작해 07:10 파일만 남겼다면 07:00은 누락입니다. 이는 파일 존재 기준이며, 대여소마다 원천에서 측정한 시각이나 누락 원인은 원본·실행 기록과 함께 확인합니다. Drive 조회 실패는 검사 실패로 기록하고 누락 개수를 확정하지 않습니다.

대시보드의 **자동 수집 현황**은 [GitHub Pages 날짜별 JSON](https://moduta.github.io/ai-backend/status/YYYY-MM-DD.json)에서 서울·대전 현황을 함께 읽습니다. URL의 `YYYY-MM-DD`를 KST 날짜로 바꾸세요. 팀원은 로그인이나 실시간 Drive 경로 설정 없이 날짜와 지역 카드를 선택할 수 있습니다. 확보 회차는 표시된 점검 시각까지 Drive에서 확인된 10분 단위 파일입니다. 같은 이름의 폴더는 ID별로 조회하고 같은 회차를 한 번만 셉니다. 게시 전 날짜와 네트워크 오류는 별도로 표시합니다. GitHub 예약과 외부·수동 호출 모두 최근 실행에 포함합니다.

**운영 설정** — 저장소의 Settings → Pages → Build and deployment → Source에서 **GitHub Actions**를 한 번 선택합니다. `develop`에 게시 워크플로우가 반영되면 **수집 현황 Pages 게시**를 수동 실행해 첫 배포를 확인할 수 있습니다. 이후 수집 또는 복구 워크플로우가 종료될 때마다 KST 오늘·어제의 현황을 대조합니다. 특정 과거 날짜를 게시하거나 재집계할 때는 수동 실행의 `date`에 날짜를 입력합니다. 이전 날짜의 요약은 전용 `collection-status-data` 브랜치에 보존하고, 기존 홈페이지·개인정보처리방침·이용약관과 날짜별 JSON을 함께 배포합니다. 게시 작업이 실패하면 이전 배포와 점검 시각이 유지됩니다. 개별 기상 파일 조회만 실패하면 해당 실행은 미확인으로 게시합니다. 공개 항목은 지역별 확보 시각, 실행 ID·시각·방식, 수집·업로드 결과와 건수, 기상 대조 건수입니다.

### 기상 누락 자동 복구

1. **정기 수집 중 재시도** — 기상청 연결 오류, HTTP 429·5xx, 일시적인 `03 NO_DATA`가 발생하면 같은 발표 시각·격자의 실패한 페이지만 1·2·4·8초 후 다시 요청합니다. 첫 요청을 포함해 페이지당 최대 5회, 총 60초 이내입니다. 복구 작업의 남은 시간이 더 짧으면 먼저 종료합니다. 모든 페이지가 검증된 격자만 저장합니다.
2. **매시 10분 복구** — [자동 수집 누락 검사 및 복구](.github/workflows/recover-collection.yml)가 실제 실행 시각을 기준으로 직전 24시간에 발표된 실황·초단기예보·단기예보를 검사합니다. 정기 수집 예정 시각에서 10분이 지난 발표분만 대상으로 삼습니다. Drive에 없는 파일만 요청하고 조회 기한이 짧은 실황을 오래된 순으로 먼저 처리합니다. 재고와 대여소 정보는 이 예약 작업에서 제외합니다.
3. **결과 확인** — 수집과 복구가 끝나면 [Pages 게시 작업](.github/workflows/collection-pages.yml)이 오늘과 어제의 현황을 다시 집계합니다. 게시 후 **자동 수집 현황 → 새로고침 → 실행 이력 → 기상만 보기**에서 확인합니다. 날짜는 최초 실행 시작일(KST)입니다. 자정 이후 복구한 전날 회차는 전날을 선택하세요.

예를 들어 23:52 수집에서 106개 중 105개를 확보하면 **최초 수집**은 **부분 성공**으로 남습니다. 다음 날 00:10 복구 후 원래 발표 시각과 격자의 파일 106개가 모두 확인되면 **기상 복구 현황**이 **복구 완료**로 바뀝니다. 실행 자체가 없던 회차도 복구 대상에 포함되며 이때는 최초 실행 행이 없으므로 Actions의 복구 보고서에서 확인합니다.

| 기상 복구 현황 | Drive 대조 결과 |
| --- | --- |
| 복구 대기 / 부분 복구 | 누락이 남아 있습니다. 처음보다 확보 건수가 늘면 부분 복구로 표시합니다. |
| 복구 완료 | 해당 회차의 모든 대상 파일이 확인됐습니다. |
| 복구 불가 | 남은 누락분이 모두 실황 API의 24시간 조회 기한을 지났습니다. 복구 보고서에서는 최종 Drive 조회 직후를 기준으로 발표 후 24시간 이상 지난 실황의 `10` 응답을 과거 조회 불가로 집계합니다. 예보와 일시적인 `03` 응답에는 이 기준을 적용하지 않습니다. |
| 미확인 / — | 미확인은 대조 실패나 기준 시각·대상 수·격자 구성 등 확인 근거가 부족한 상태입니다. 정상 수집·업로드로 별도 검사가 필요 없는 회차에는 —를 표시합니다. |

기상 수집 요약에는 `--grids`로 지정한 목록을 포함해 실제 계획에 사용한 격자 집합의 SHA-256을 `grid_sha256`으로 기록합니다. 파일 수와 격자 구성이 모두 일치할 때만 Drive 파일을 대조합니다. 해시가 없는 과거 실패 기록이나 격자 구성이 달라진 회차는 **미확인**으로 표시합니다. 격자의 나열 순서와 중복 행은 결과에 영향을 주지 않습니다.

예약을 기다리지 않고 검사하려면 GitHub Actions에서 **자동 수집 누락 검사 및 복구 → Run workflow → develop**을 선택하고 `weather_only`를 켠 뒤 날짜 두 칸을 비웁니다. 기간을 지정할 때는 `weather_only`를 끄고 시작일과 종료일을 모두 입력합니다. 이틀 전이나 그보다 오래된 날짜는 **수집 현황 Pages 게시**의 `date`로 별도 재집계합니다. 재수집한 원본의 실제 수신 시각은 유지하며, 과거 예측 시점에 아직 받지 못한 자료는 학습 입력에서 제외합니다.

### 자동 수집 현황에서 누락 검사 및 복구

**자동 수집 현황 → 조회 날짜(KST) → 검사 기간 → 누락 검사 및 자동 복구** 순서로 실행합니다.
기본은 조회일 하루이며, 오늘을 포함한 최근 7일 안에서 조회일을 마지막 날로 지정합니다.
서울·대전 전체와 공통 날씨 격자를 함께 검사합니다. 지역 카드 선택은 시간대 표시만 바꿉니다.

- 일반 조회는 기존처럼 인증이 필요 없습니다. 복구는 `develop`에 [복구 워크플로우](.github/workflows/recover-collection.yml)가 반영된 뒤 사용할 수 있습니다. 운영자는 `MoDuTa/ai-backend` 한 저장소에만 Actions 읽기·쓰기가 허용된 GitHub fine-grained PAT를 로컬 `.env`의 `MODUTA_RECOVERY_TOKEN`에 넣고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 시작합니다. 토큰이 있는 대시보드는 로컬에서만 사용합니다. 토큰을 Git이나 Drive에 올리지 않습니다.
- 복구는 전용 Actions 러너에서 기존 `RCLONE_CONFIG`, `SEOUL_API_KEY`, `DATA_GO_KR_API_KEY`를 사용합니다. GitHub Actions 화면에서도 **자동 수집 누락 검사 및 복구**에 시작일과 종료일을 지정할 수 있습니다. 같은 복구 요청은 순서대로 실행됩니다.
- Pages와 로컬 동기화 상태를 거치지 않고 Drive의 날짜·회차·격자별 파일 이름을 대조합니다. 같은 이름의 폴더를 모두 확인하며 Drive 조회 오류를 누락으로 세지 않습니다. 기존 파일의 내용 손상 검사는 포함하지 않습니다.
- **10분 재고**는 끝난 구간만 검사합니다. 과거 시점은 재조회할 수 없어 누락으로 남깁니다. 정기 실행 중 지역 한 곳이 실패하면 그 지역만 15초, 45초, 90초 간격으로 최대 세 번 더 요청합니다. 지역별 모든 페이지가 같은 10분 구간 안에 수신돼야 합니다. 기존 HTTP 요청 단위 재시도와 별도입니다.
- **서울 시간별 재고**는 3시간 이상 지난 정각을 조회합니다. **날씨**는 예정 시각(매시 52분, 단기예보는 02시부터 3시간마다 22분)에서 10분이 지난 발표분만 원래 기준 시각·격자로 요청합니다. 조회 기한이 지난 실황에 기상청이 코드 10을 반환하면 과거 조회 불가로 분류합니다. 다른 응답 오류는 실패 사유를 기록합니다. **대여소 기본정보**는 오늘 00:30 이후 당일분만 복구합니다.
- 검증된 원본을 최대 100개씩 기존 경로에 업로드하고 Drive에 다시 나타난 파일을 집계합니다. 40분이 지나면 묶음 안에서도 새 API 요청을 중단하고 미시도로 기록합니다. 마지막 전송에 2분, Drive 재조회에 6분을 추가로 확보해 55분 실행 제한 전에 보고서를 남깁니다. 남은 실패·미시도 항목은 같은 기간을 다시 실행해 처리합니다. 실행 요약과 14일간 보관하는 `recovery.json`에서 남은 경로와 사유를 확인할 수 있습니다. 화면을 닫아도 시작한 Actions 작업은 계속됩니다.
