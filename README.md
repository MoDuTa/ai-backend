# MoDuTa AI Backend

서울 따릉이와 대전 타슈의 대여·반납 수요를 예측하고 재배치 정책을 검증하는 AI 서비스입니다. [V3 학습 워크플로우](AGENTS.md#v3-피처-비교-빠른-시작)에서 월별 학습셋을 재사용해 피처 조합을 순차 학습하고 지역별 성능을 비교할 수 있습니다.

## 서울·대전 월별 공통 학습셋

**데이터 목록·생성 → 기간 선택 → 월별 공통 학습셋**을 켜고 판본과 기간을 고릅니다. 입력 확인 후 월별 준비 상태를 보고 생성합니다. 선택 자료가 없는 달에도 같은 열을 저장합니다. **학습**에서 같은 지역·예측 시간·판본을 고른 뒤 학습 월과 검증 월을 바꾸면 보유율을 다시 계산합니다. **자동 선택**은 두 기간 모두 유효한 묶음만 사용합니다. 일부 결측과 검증 자료 없음은 **직접 선택**에서 확인하세요. 아래는 임시 입력을 준비한 경우의 60분 예시입니다.

~~~powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --output-dir data/example-sets --region seoul --month 2024-05 --max-minutes 60 --unified-revision 1
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --output-dir data/example-sets --region daejeon --month 2025-06 --max-minutes 60 --target-policy A --unified-revision 1
~~~

**공통 학습셋 v2**는 월마다 피처를 한 번 저장합니다. 학습·검증 월을 정한 뒤 서울은 **정답에 추정 0건 포함**을 켜면 T01에서 T02로 바뀝니다. 대전은 A가 기본입니다. B와 C는 같은 V4 정답을 읽고 C는 추정 칸이 있는 학습 구간에 가중치 0.5를 적용합니다. 정답을 고른 뒤 피처를 선택하세요. 근거가 부족한 월은 표시된 정제를 완료하고 같은 판본으로 기간 생성을 다시 실행하면 추정 정답만 추가됩니다.

일반 학습과 Optuna CLI의 공통 프로필에서는 서울은 `--target-policy T01` 또는 `--target-policy T02`, 대전은 `--target-policy A`, `B`, `C` 중 하나를 지정합니다. 워크플로우 CLI에서는 서울 T02에 `--include-estimated-zeros`, 대전은 `--target-policy B` 또는 `--target-policy C`를 사용합니다. 단일 정답 폴더는 저장된 기준으로만 읽습니다. 서로 다른 서울 정답의 모델은 Q04 공통 실측 표본으로 평가합니다.

기존 명시적 생성은 그대로 사용할 수 있습니다. 공통 생성 시 `--features`는 생략합니다. 워크플로우 CLI에서도 `--unified-revision`으로 판본을 정하고 `--training-features`로 이번 학습 범위를 정합니다. [판본 관리와 검증 예시](docs/unified-training-dataset.md)를 참고하세요.

팀원과 코딩 에이전트가 수집·정제·학습 작업을 이어갈 때는 [작업 가이드](AGENTS.md)를 참고하세요.

서울 모델 C를 인계받았다면 [서울 학습 인계 요약](docs/seoul/QUICKSTART.md)부터 읽으세요. [환경 준비](docs/seoul/README.md), [월별 생성](docs/seoul/04-dataset.md), [첫 학습](docs/seoul/05-training.md)을 따라 실행하고 [상세 테스트 명세](seoul-training-tests.md)에 케이스별 결과를 기록하세요.

대전 타슈 모델 C를 인계받았다면 [대전 학습 인계 요약](docs/daejeon/QUICKSTART.md)부터 읽으세요. [환경 준비](docs/daejeon/README.md), [월별 생성](docs/daejeon/04-dataset.md), [첫 학습](docs/daejeon/05-training.md)을 따라 실행하고 [실험 진행표](docs/daejeon/08-experiments.md)에 결과를 기록하세요.

강화학습과 재배치 시뮬레이터는 [설계 요약과 작업 순서](docs/reinforcement/README.md)에서 시작하세요. [구현 계획](docs/reinforcement/implementation-plan.md)에는 기존 코드의 재사용 범위와 커밋별 완료 기준이 있습니다. 현재 화면에서 실행할 수 있는 기능은 [지역별 실행 안내](#재배치-실험의-지역-선택)를 참고하세요.

피처 조합의 폴더명이 추정 0건 접미사를 포함해 255바이트를 초과하면 정렬한 조합명에서 SHA-256 앞 32자리를 구해 `features-set_<ID>`로 줄입니다. 추정 0건 접미사는 유지합니다. 로컬 목록은 월별 `manifest.json`의 `feature_groups`로 조합을 확인하며 원격 화면에는 ID가 표시됩니다.

서울에서 피처를 선택해 생성하면 기상·강수형태에는 `-wx2`, 해면기압에는 `-pa1`을 조합명에 추가합니다. 두 정책을 함께 쓰면 `-wx2-pa1`이고 추정 0건 표시는 마지막에 붙습니다. 로컬과 Drive에서 같은 이름을 사용합니다. 이전 경로도 조회할 수 있으며 새 정책으로 실험하려면 새 조합으로 대상 월을 모두 생성하세요. 같은 버전의 다른 산출물은 자동 교체하지 않습니다.

## 폴더 구조

[저장소 경로와 전환 기준](docs/storage-layout.md)에서 기존 서울 경로와 지역별 경로의 대응 관계를 확인할 수 있습니다. `--drive-root`와 `MODUTA_DRIVE_ROOT`에는 두 구조 모두 **bike-ai 루트**를 지정하세요. 별도 폴더 이동 없이 기존 환경을 그대로 사용할 수 있습니다.

```text
ai-backend/
├─ src/ai_backend/
│  ├─ core/             # 로컬 기본 설정, 지역별 공유 폴더 선택
│  ├─ storage/          # 로컬·Drive 경계 검사, 기존 입력 경로 호환
│  ├─ config/datasets.toml # Drive 데이터 경로, 기간 기준, 선택 피처 정의
│  ├─ drive/            # Google OAuth, 카탈로그 조회, 실행 PC별 작업 요청·진행 이력 저장
│  │  └─ worker.py      # 지정 PC의 대기 요청 감지, 진행 이력과 게시 복구
│  ├─ preprocessing/    # 원본 데이터 정제 및 대여소별 10분 실적 집계
│  │  └─ sdot.py         # S-DoT 유동인구를 대여소·요일·10분대별로 정리
│  ├─ features/         # 평균 이용량 계산 및 학습 입력 생성
│  │  ├─ catalog_index.py         # 지역별 파일 탐색과 등록·미등록 분류
│  │  ├─ drive_catalog.py         # 기본 설정, 공유 카탈로그와 사용자 피처 연결
│  │  ├─ dataset_catalog.py       # 보유 목록, 수록 기간과 실제 한 행 조회
│  │  ├─ monthly_inputs.py        # 월별 필수 입력과 선택 피처 탐색
│  │  ├─ monthly_context.py       # 교통·행사 피처 집계
│  │  ├─ seoul_weather.py         # 서울 시간별 실황 정제와 대여소별 기상 연결
│  │  ├─ monthly_quality.py       # 대여소·시각 키, 결측률, 정답 확보율 검사
│  │  ├─ build_monthly_dataset.py # 월별 피처·정답 파일 생성
│  │  └─ upgrade_targets.py       # 기존 월별 피처를 재사용해 120분 정답 생성
│  ├─ training/         # 정답 생성, 학습 및 평가
│  │  ├─ build_targets.py         # 최대 120분까지 구간별 대여·반납 정답 생성
│  │  ├─ model_c_data.py         # 월별 피처·정답 결합과 범주 인코딩
│  │  ├─ model_c_metrics.py      # 대여·반납량 및 실측 재고 검증
│  │  ├─ q04.py                  # 서울 모델 C의 대여소·시각과 실측 평가셋 고정
│  │  ├─ q04_scoring.py          # 저장한 여러 모델을 같은 실측 표본에서 재채점
│  │  ├─ model_catalog.py        # 로컬·공유 Drive 모델 실행 탐색
│  │  ├─ run_history.py          # 로컬 MLflow 실행 기록과 Drive 공유
│  │  ├─ evaluate_model_c.py     # 저장된 모델로 월별 데이터 재검증
│  │  ├─ train_model_c.py        # 모델 C 학습·검증
│  │  ├─ worker_process.py       # 타깃별 워커 실행·진행률 전달·종료 확인
│  │  ├─ target_worker.py        # LightGBM·XGBoost·Random Forest 단일 모델 학습
│  │  ├─ catboost_worker.py      # CatBoost 전용 Pool 학습
│  │  ├─ model_artifacts.py      # 타깃별 중간 저장·무결성 확인과 실행 폴더 확정
│  │  ├─ worker_model.py         # 공유 입력 버전 확인, 모델 C 실행과 결과 게시
│  │  ├─ study_sharing.py        # 완료 Study의 Drive 게시·검증·조회
│  │  ├─ tuning_origin.py         # 재학습에 사용한 원본 Study·Trial 식별
│  │  ├─ tuning_comparison.py     # 기본·튜닝 모델의 학습 조건 확인
│  │  ├─ tuning_context.py       # 학습 탭·워크플로우·CLI의 지역별 입력과 Study 확인
│  │  ├─ tuning_space.py         # 알고리즘별 Optuna 탐색 범위 및 조건 검증
│  │  ├─ tuning_storage.py       # 로컬 SQLite Study 저장·재개
│  │  ├─ tuning_tracking.py      # MLflow Study와 Trial 실행 기록
│  │  └─ tune_model_c.py         # 한 Study에서 네 회귀 모델의 공통 설정 탐색
│  ├─ prediction/       # 최신 입력 조회, 모델 추론 및 결과 저장
│  ├─ rebalancing/      # 지역별 재배치 실험 (실자료 지원은 서울)
│  │  ├─ regions.py     # 지역별 입력 로더·판본·모의 센터 수와 로컬 경로
│  │  ├─ adapters/base.py # 하루 입력 CityDay와 주변 대여소 탐색
│  │  ├─ adapters/seoul.py # 서울 기준판·자정 재고·운행 로딩과 입력 누락 진단
│  │  ├─ adapters/seoul_average.py # 서울 월별 평소 이용량의 기간 검증과 조회
│  │  ├─ predictors.py  # 고정 수요 가상 예측기와 과거 평균 예측기
│  │  ├─ observations.py # 서울 전체 대여소와 담당 센터의 정책 입력
│  │  ├─ joint_policy.py # 마일리지·트럭 개입 행동 검사와 일괄 추론
│  │  ├─ gym_env.py    # 선택 그룹 rl에서 실행하는 서울 하루 Gymnasium 환경
│  │  ├─ mileage_model.py # 모델 E와 F의 공유 정책망·가치망과 추론
│  │  ├─ mileage_training.py # 서울 보상과 지점별 확률비를 사용하는 PPO 학습
│  │  ├─ policy_checkpoints.py # E·F 정책 복원, 입력 판본과 학습 상태 검증
│  │  ├─ experiments.py  # 서울 A~G 일괄 실행과 검증 결과 저장
│  │  ├─ fieldops/workload.py # 정책 요청·신규 배정·완료 수량 집계
│  │  ├─ contracts/     # 상태·예측·정책·배차·저장 규약
│  │  └─ engine/        # 10분 단위 실적 갱신, 사건 실행과 자전거 수량 보존 검사
│  │     └─ inventory.py # 시점별 예상 재고와 2시간 단위 최소·적정·최대 재고
│  ├─ flows/            # Prefect 워크플로와 실행 주기
│  │  ├─ training_pipeline.py # 정제·생성·품질·학습·검증·공유 실행
│  │  ├─ tuning_pipeline.py   # Optuna 실행 및 Prefect 재시도
│  │  └─ workflow_state.py    # 요청과 단계별 상태·재시도 기록
│  ├─ ui/               # NiceGUI 학습 관리 화면
│  │  ├─ dashboard.py   # 로컬 학습 관리 탭과 지역 전환
│  │  ├─ rl_workspace.py # 서울·대전 강화학습 설정·진행·저장 정책 상세
│  │  ├─ rl_training.py  # E·F 학습 진행 집계와 저장 후 중단
│  │  ├─ rl_runs.py      # 학습 조건 검증과 로컬 정책 목록
│  │  ├─ remote_dashboard.py # 공유 학습셋 선택, PC별 요청 등록과 상태 조회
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
│  └─ api/              # 지자체별 FastAPI 계약과 서울 전체 계획·트럭 목표 갱신
├─ scripts/             # 수동 실행 스크립트와 스모크 테스트
├─ tests/               # 자동화 테스트
├─ data/                # 로컬 데이터 작업 폴더, Git 제외
└─ pyproject.toml       # Python 프로젝트와 의존성 설정
```

정제부터 운영까지 아래 순서로 구현합니다.

1. `preprocessing/`에서 대여·반납 실적, 정각 실측 재고, 교통 승하차 및 문화행사 자료를 정리합니다.
2. `features/`에서 0건과 결측을 구분하고 예측 기준 시각 이전 기록으로 평균 대여·반납량을 계산합니다. 월별 학습셋 생성에서는 달력·공휴일, 날씨, 주변 교통·행사·유동인구 정보를 선택해 대여소와 기준 시각에 연결합니다.
3. `training/`에서 LightGBM·XGBoost·CatBoost·Random Forest 중 하나로 예측 구간마다 대여와 반납 모델을 각각 학습합니다. 최대 60분이면 4개, 120분이면 6개입니다. 현재 재고에 누적 예상 반납량을 더하고 누적 예상 대여량을 뺍니다. 정각 기준 60분·120분 예측은 시작·종료 실측 재고가 있을 때 평가합니다.
4. `api/`는 [지자체 통합 API 계약](#지자체-통합-api-계약)을 검증하고 지정일의 저장 모델과 피처로 [서울 전체 계획](#서울-full_plan-로컬-검증)과 [트럭 목표 갱신](#truck_targets-요청)을 처리합니다. 실시간 피처 생성과 10분 주기 호출은 별도입니다.

모델 C의 구간과 대여·반납 정답 열 순서는 [prediction_horizons.py](src/ai_backend/training/prediction_horizons.py)에서 정의합니다. 월별 생성과 학습, 평가, 공유에서 같은 예측 구성을 사용합니다. 새 웹 화면은 **120분 · 모델 6개**로 시작합니다. 0~30분, 30~60분, 60~120분 구간별로 대여량과 반납량을 각각 예측합니다. 60분을 선택하면 앞 두 구간만 사용합니다.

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

### 추정 0건 v2 원격 작업 배포 순서

웹은 대상 PC의 Worker 버전을 자동으로 확인하지 않습니다. 60분 요청도 추정 0건 v2 학습셋을 선택하면 구버전 Worker에서 실패할 수 있습니다.

1. 웹·CLI에서 새 요청 접수를 잠시 멈추고 기존 대기·실행 건을 처리한 뒤 Worker를 종료합니다.
2. 대상 PC마다 v2를 지원하는 동일한 배포 커밋으로 업데이트합니다. 아래 명령으로 의존성을 맞추고 기존 PC ID와 설정을 유지해 `--check` 후 Worker를 재시작합니다. 이 검사는 연결과 대기 건수만 확인합니다.
3. 웹과 요청 CLI도 같은 버전으로 업데이트합니다. 소규모 60분 v2 요청을 한 건 보내서 Worker의 학습과 결과 게시까지 확인한 뒤 전체 접수를 재개합니다. 업데이트하지 못한 PC에는 v2 요청을 보내지 않습니다.
4. 구버전 Worker에서 이미 실패로 끝난 요청은 업데이트 후 새 작업 ID로 등록합니다. 웹 접수 시 월별 `manifest.json`을 읽지 못하면 ID 예약 전에 중단됩니다. 이 경우 Drive 권한과 동기화 상태를 확인하고 명세를 다시 읽을 수 있을 때 접수합니다.

### PC Worker 실행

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

### 학습 요청 서버

기존 로컬 대시보드와 별도로 [원격 요청 화면](http://127.0.0.1:8081)을 실행합니다. 서버는 Drive API로 서울 학습셋과 작업 상태를 조회하고 요청을 저장합니다. 로컬 학습기와 MLflow·Prefect를 로드하지 않습니다. **원격 웹**에서만 Google 로그인을 적용합니다.

1. 서버의 Drive 접근용으로 위의 `login --jobs`를 완료하거나 서버 전용 인증 정보를 설정합니다. 웹 로그인도 `MODUTA_GOOGLE_CLIENT_FILE`의 웹 클라이언트를 사용하며, 접속자에게는 `openid email`만 요청합니다.
2. `.env`에 `ALLOWED_EMAILS=member1@gmail.com,member2@example.org`처럼 Google 계정 이메일을 등록합니다. 빈 목록이나 잘못된 형식은 시작을 차단합니다. 변경 후 서버를 재시작합니다. Google OAuth 앱이 테스트 중이면 해당 계정도 Google의 테스트 사용자 목록에 등록합니다.
3. Google Cloud의 웹 클라이언트에 **접속 주소 + `/auth/google/callback`** 을 승인된 리디렉션 URI로 추가합니다. 기본 주소는 `http://127.0.0.1:8081/auth/google/callback`입니다. 기존 Drive 인증 주소를 쓰려면 `PORT=8080`으로 설정하고 로컬 대시보드와 Drive 로그인 명령이 8080을 사용하지 않을 때 실행합니다. 포트를 바꾸면 Google에 등록한 주소도 일치해야 합니다.
4. 실행 대상 PC의 ID를 `MODUTA_WORKER_IDS=desktop,laptop`처럼 등록하고 [Drive 작업 요청과 진행 상태](#drive-작업-요청과-진행-상태)의 `init`으로 각 PC 폴더를 준비합니다. 설정된 목록은 접속 상태를 나타내지 않습니다. 비워 두면 학습셋만 조회할 수 있습니다. 허용 계정은 등록된 모든 PC의 요청과 이력을 공유합니다. 로그인한 이메일이 `operator_id`로 Drive 요청 및 학습 기록에 남습니다.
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

### 학습 관리 화면

프로젝트 루트에서 실행한 뒤 [로컬 학습 관리 화면](http://127.0.0.1:8080)을 엽니다. 다른 포트는 `--port 8081`처럼 지정합니다.

```powershell
uv run --locked python -m ai_backend.ui.dashboard
```

**브라우저 연결과 화면 복원**

- 로컬 학습 관리와 원격 요청 화면은 연결이 끊긴 뒤 NiceGUI가 같은 화면을 최대 60초 보관합니다. 정상 재연결 시 Drive 목록을 다시 읽지 않습니다. 페이지가 새로 만들어지면 같은 탭의 저장값을 읽고 현재 목록을 다시 조회합니다. 탭을 닫고 새로 열면 초기 화면으로 시작할 수 있습니다.
- 입력 초안은 탭의 `sessionStorage`에 저장합니다. 원격 화면에서는 로그인 계정별로 구분합니다. 로컬에서 직접 연결한 Drive 경로는 같은 브라우저의 `localStorage`에도 남습니다. 시작 경로 설정이 바뀌면 이전 탭의 초안을 초기화합니다. 브라우저 저장소 읽기는 호출당 최대 5초 기다리며 응답이 없으면 기존 저장값을 지우지 않고 사용 가능한 설정으로 엽니다. 경로를 직접 확인한 후 **목록 새로고침**으로 다시 조회할 수 있습니다.
- 창을 닫아도 서버가 실행 중이면 이미 시작한 작업은 계속됩니다. **학습**, **성능 검증**, **워크플로우**에서 진행 상태를 확인하세요. 다른 탭에서 검증을 마쳤다면 **모델 새로고침**으로 결과를 읽습니다. 원격 요청의 응답이 끊겼다면 선택한 PC의 **이력 새로고침**으로 등록 여부부터 확인하세요. 화면 복원이 자동으로 요청을 제출하지는 않습니다. 검증 결과가 로컬에만 저장된 경우 실행 ID와 MLflow 기록 또는 Drive 게시 경고를 확인하세요.
- 원격 요청은 게시 전에 현재 탭에 실행 PC와 요청 ID를 저장합니다. 저장을 확인하지 못하면 게시를 보류합니다. 같은 화면에서는 **같은 요청 다시 확인**을 사용하세요. 페이지를 다시 열면 계정·PC·요청 ID가 일치하는 학습 요청을 이력에서 찾습니다. 확인되지 않는 경우 **이력 새로고침**을 먼저 사용하세요. **이력 확인 종료 후 빈 양식 열기**는 기존 요청을 취소하지 않으므로 중복 등록에 주의하세요. 이전 탭 상태를 읽지 못하면 이력 조회만 가능하며 페이지를 다시 열어야 등록할 수 있습니다.
- NiceGUI 4.1.0에서 서버 전역 대기를 60초로 설정하면 Engine.IO ping 간격이 48초, 응답 제한이 24초가 됩니다. 두 화면은 `@ui.page`에만 60초를 지정해 기존 4초 간격과 2초 응답 제한을 유지합니다. 보관 시간은 서버가 단절을 인지한 뒤부터 계산합니다. 인증 만료나 handshake 실패 등으로 먼저 새로고침될 수 있습니다.
- 운영 프록시의 WebSocket 업그레이드, 유휴 연결 제한, 재연결 시 같은 프로세스로의 라우팅과 인증 만료 처리는 배포 환경에서 확인해야 합니다. 프록시 유휴 제한이 heartbeat 간격과 응답 대기 합계인 6초보다 충분히 긴지 확인하세요. 저장소에서 실제 운영 제한값은 확인되지 않았습니다. 서버 재시작, OS 절전, 브라우저의 탭 강제 제거 시 기존 연결은 보장되지 않습니다.
- `ai_backend.ui.connection` 로거의 INFO에서 연결 종료, 재연결 성공, 재연결 없는 화면 만료를 구분합니다. 만료에는 정상적인 탭 종료도 포함됩니다. 저장값 읽기 지연, 복원 오류와 Drive 목록 조회 실패는 WARNING에서 확인합니다.

월별 학습셋 생성, 학습, 재검증, 정각 재고 및 교통 승하차 정제의 DuckDB 메모리 한도는 기본 `2GB`입니다. PC의 여유 메모리에 맞게 `.env`의 `MODUTA_DUCKDB_MEMORY_LIMIT`를 조정하고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 실행합니다. 실행 중인 화면에 적용하려면 대시보드를 다시 시작합니다. 이 값은 DuckDB 버퍼의 한도이며 Python 프로세스 전체 메모리 사용량은 더 클 수 있습니다. [DuckDB 메모리 설정](https://duckdb.org/docs/current/configuration/pragmas#memory-limit)

#### 서울 월별 학습셋의 메모리 조절

서울은 한 대여소의 한 달을 유지한 채 대여소 번호 순으로 나눠 처리합니다. 100곳씩이면 31일 기준 한 번에 최대 약 45만 개의 대여소·시각 키를 처리합니다. 피처와 정답은 월별 Parquet 한 개씩 생성하고, 중복 키와 피처·정답 연결도 대여소 범위별로 검사합니다.

| `.env` 설정 | 기본값 | 조절 기준 |
| --- | --- | --- |
| `MODUTA_DUCKDB_MEMORY_LIMIT` | `2GB` | 기존 DuckDB 연결별 버퍼 한도입니다. 이전에 설정한 값이 있으면 그 값을 사용합니다. |
| `MODUTA_DUCKDB_THREADS` | `2` | 월별 생성 중 메모리가 부족하면 `1`로 낮춰 봅니다. 모델 학습 스레드와는 별개입니다. |
| `MODUTA_STATION_BATCH_SIZE` | `100` | 서울 월별 피처·정답 생성과 N-D 이웃 실적 사전 집계에서 한 번에 처리하는 대여소 수입니다. 메모리가 부족하면 `50`, `25` 순서로 줄입니다. 작을수록 쿼리 반복 횟수가 늘어납니다. |
| `MODUTA_SCRATCH_DIR` | OS 임시 폴더 | 여유 공간이 있는 로컬 SSD 폴더를 지정합니다. 서울 월별 입력 확인, 사용자 피처 열 조회·등록, 월별 생성은 각각 이 경로 아래 별도 임시 폴더를 사용합니다. 월별 생성 시 게시 전 파일도 여기에 저장합니다. 정상 종료와 처리 가능한 오류 발생 시 DuckDB 연결을 닫고 해당 작업의 폴더만 정리합니다. |

스레드 수와 배치 크기는 양의 정수입니다. 설정 변경 후 대시보드를 재시작합니다. 피처와 정답은 각각 처리한 대여소 수와 경과 시간을 표시합니다. 실패 시 마지막으로 완료한 배치와 단계, 오류를 확인하세요. 재시도하면 그 달을 처음부터 다시 만듭니다. 입력 검증이나 원본 집계는 월 단위로 수행하는 부분이 있어 배치를 줄여도 모든 단계의 메모리가 비례해 줄어들지는 않습니다.

Windows에서 `WinError 206`이 뜨면 출력이나 공유 경로가 너무 긴지 확인합니다. 특히 F 조합을 공유할 때는 임시 폴더 이름까지 포함됩니다. 로컬 경로를 짧게 두거나, 긴 경로를 지원하는 환경에서는 절대 경로 앞에 `\\?\`를 붙이는 방법이 있습니다. 예를 들어 `.env`에 `MODUTA_DRIVE_ROOT=\\?\G:\팀공유\bike-ai`처럼 지정합니다. 해당 형식으로 임시 공유 폴더의 게시와 재조회를 검증했습니다. 실제 Drive 클라이언트의 동기화 상태는 별도로 확인하세요.

**개발용 실데이터 측정**

저장소 루트에서 `$drive`를 공유 `bike-ai` 경로로 지정하고 아래처럼 새 로컬 출력 폴더를 사용합니다. 측정 스크립트는 Drive에 결과를 게시하지 않습니다.

```powershell
uv run --locked --env-file .env python scripts/benchmark_monthly_dataset.py "$drive" 2025-01 --profile basic --output data/bench-basic
uv run --locked --env-file .env python scripts/benchmark_monthly_dataset.py "$drive" 2025-01 --profile C --output data/bench-c
uv run --locked --env-file .env python scripts/benchmark_monthly_dataset.py "$drive" 2025-01 --profile F --estimated --output data/bench-f
```

120분 기준입니다. `basic`은 월·계절·주말·거치대 수·NASA SRTM 고도·공휴일·격자 날씨·강수형태·해면기압을 선택합니다. C는 평소 이용량 P-F와 출퇴근 순유입량을 추가하고, F는 C에 직전 이용량 T4와 N-D 이웃 세 그룹을 더합니다. `--estimated`는 추정 0건을 포함합니다. 로그의 `elapsed_s`는 시작부터 누적한 초, `peak_rss_mib`는 0.2초 간격으로 관측한 단계별 프로세스 메모리 최댓값입니다.

파일 내부의 행 묶음이 달라지면 값이 같아도 체크섬과 학습셋 ID가 달라질 수 있습니다. 기존 공유본을 보존하고 동등성 검증에서는 대여소·시각 키와 각 열의 값, 결측 위치, 품질 통계를 대조합니다.

#### 보유 데이터 확인

**데이터 목록·생성** 탭에서 공유 Drive의 `bike-ai` 폴더를 지정합니다. 시작 경로는 `--drive-root`나 `MODUTA_DRIVE_ROOT`로 지정할 수도 있습니다. 화면에서 연결한 경로는 같은 브라우저에 저장합니다. 처음 열 때 선택한 지역의 원본과 정제 폴더를 탐색합니다. 팀원이 파일을 추가·이동·삭제했다면 내 PC의 Drive 동기화가 끝난 뒤 **목록 새로고침**을 누르세요. **보유 데이터**에서 원본·정제 파일, 설정한 학습셋 폴더와 공유 Drive의 `training_sets/`를 확인합니다. 등록된 데이터는 설명과 수록 기간 기준을 표시하고, 새 경로는 **미등록**으로 표시합니다. 지원 형식의 파일은 실제 한 행을 미리 볼 수 있습니다.

- **목록 갱신**은 실제 폴더를 탐색한 결과입니다. **최근 1분 이내 목록 재사용**은 같은 서버에서 같은 Drive·지역·예측 시간·공유 카탈로그 버전으로 화면을 다시 열 때 표시됩니다. 수동 새로고침은 1분을 기다리지 않고 폴더를 다시 읽습니다.
- 보유 데이터 목록과 새 사용자 피처에는 실제 파일 경로를 사용하세요. Drive 내부를 가리키는 심볼릭 링크와 Windows 정션도 목록에서 제외합니다. 기존 피처의 참조 조건은 [연결 경로와 조회 실패](docs/storage-layout.md#연결-경로와-조회-실패)를 참고하세요.
- 공유 카탈로그와 사용자 피처 정의, 학습셋 게시 상태는 매번 확인합니다. 수록 기간은 파일 크기와 수정 시각 등 파일 정보가 같을 때 최대 5분간 재사용합니다. 학습 입력과 체크섬 검증에는 목록 캐시를 쓰지 않습니다.
- 화면의 조회 시간은 폴더 연결부터 목록과 피처 경로를 확인할 때까지입니다. [목록 조회 방식과 검증 기준](docs/storage-layout.md#보유-데이터-목록-조회)을 참고하세요.

상단 **지역**에서는 **서울**과 **대전**만 선택할 수 있습니다. 서울은 기본 선택이며 기존 경로의 서울 자료와 공통 입력을 사용합니다. Drive 연결이 끊겨도 서울과 대전을 전환해 이 PC에 저장한 학습셋과 검증 기록을 조회하고 시뮬레이션을 재생할 수 있습니다. 대전의 원본·정제 자료와 공유 학습셋은 연결된 Drive에 `regions/daejeon/` 폴더가 있을 때 표시됩니다. 전국 API의 `page_*.json.gz`도 실제 행을 미리 볼 수 있습니다. 월별 학습셋 생성과 성능 검증은 두 지역에서 지원합니다. 두 지역 모두 학습 탭에서 모델을 학습할 수 있습니다. 대전은 [모델 C 학습 CLI](#대전-모델-c-학습-cli)도 지원합니다.

**지역 → 대전 → 보유 데이터**에서 [등록된 자료](src/ai_backend/config/daejeon.toml)의 이름을 누르면 수록 기간, 파일 목록과 예시 행을 볼 수 있습니다. 10분 실적, 평소·최근 이용량, 모델 C 정답은 각각 월별 파일을 한 항목에 묶습니다. 대전과 공통으로 쓰는 공휴일과 전국 API의 대전 대여소 자료는 본래 경로에서 읽습니다. 대시보드를 재시작하면 등록 변경이 반영되며, 이후 같은 유형의 파일을 추가하면 목록 새로고침으로 확인할 수 있습니다.

서울에서 월을 고르면 그 월에 사용할 수 있는 입력과 입력별 파일명·생성되는 피처 컬럼·한국어 의미를 표시합니다. 대여소 기준판과 월별 10분 대여·반납 집계는 필수이며, 공휴일 원본과 정제된 날씨·강수형태·버스·지하철·행사·S-DoT는 해당 월 자료가 준비되면 선택할 수 있습니다. 기본 데이터의 설명과 경로는 [데이터 등록 파일](src/ai_backend/config/datasets.toml)에 관리합니다.

#### 대전 정답 생성 정책

**지역 → 대전 → 데이터 목록 및 생성 → 대전 정답 정책**에서 선택합니다. 기본값은 A입니다. **빈 칸은 언제 0건이 되나요?**를 열면 판정 근거와 예시를 볼 수 있습니다. **워크플로우**에서도 같은 선택지를 제공합니다. 선택한 정책은 해당 실행의 모든 월에 적용되고 재시도할 때도 유지됩니다.

월별 생성과 통합 실행 CLI에서는 `--target-policy`로 선택합니다. Python에서는 `build_monthly_dataset(..., region="daejeon", target_policy="C")`처럼 지정합니다. 최대 예측 시간 30·60·120분에 맞춰 대전 월별 생성기는 정답을 각각 2·4·6개 저장합니다. 학습과 평가도 같은 구간을 사용합니다.

| 정책 | 구간별 정답을 만드는 방법 | 학습 가중치 |
|---|---|---|
| A (기본) | 각 구간에 필요한 10분 칸이 모두 기록된 경우만 합산합니다. | 모두 1 |
| B | 실기록 또는 V4 추정 0건으로 모든 칸이 채워진 구간을 합산합니다. | 모두 1 |
| C | B와 같은 정답에 구간별 가중치를 적용합니다. | 기록만 있으면 1, 한 칸 이상 추정했으면 0.5 |

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset `
  --drive-root "$drive" --region daejeon --month 2025-04 --target-policy C
```

대전에서 최대 예측 시간을 **120분**으로 선택하면 기존 정답 4개에 `target_rental_60_120`과 `target_return_60_120`을 추가합니다. 07:10 기준 08:10 이상 09:10 미만의 10분 칸 6개를 합산합니다. 각 구간은 독립적으로 유효성을 검사합니다. B·C는 `estimated_slots_60_120`과 `weight_60_120`도 저장합니다. 미확인 구간은 가중치도 결측입니다.

최대 예측 시간은 30·60·120분이며 기본값은 60분입니다. `manifest.json`에 `max_minutes`, `target_columns`와 대전의 `target_horizon_minutes`, `target_windows`를 기록합니다. 내부 ID가 없는 A 입력은 선택한 시간에 맞는 기록 기반 정제본이 필요합니다. `quality.json`의 `target_coverage`에서 각 정답의 확보율을, `complete_120m_rows`에서 여섯 정답을 모두 갖춘 피처 행 수를 확인합니다.

B·C에는 내부 ID v1, 보정본, 타슈 10분 실적과 각 manifest가 필요합니다. 월말까지의 자료로 활동 등급과 도시 거래량, 양쪽 거래 간격을 다시 검사하며, 미확인 칸이 있는 구간은 결측으로 둡니다. 같은 분할에서 다음 달의 실기록은 월말 정답에 사용할 수 있습니다. 다음 달의 추정 0건은 앞 달에 넣지 않습니다. 서울의 `--include-estimated-zeros` 옵션과 함께 쓸 수 없습니다.

출력 폴더는 A의 기존 경로에 B는 `-daejeon_b_v1`, C는 `-daejeon_c_v1`을 붙입니다. B·C의 `targets.parquet`에 각 구간의 추정 칸 수와 학습 가중치를 저장합니다. 이 열들은 입력 피처에서 제외하고 검증·테스트 지표에는 가중치를 적용하지 않습니다.

**학습**에서 피처 조합과 정책이 표시된 학습셋을 고릅니다. 정책은 생성할 때 확정되므로 학습할 때 다시 지정하지 않습니다. 월 선택 요약, 워크플로우 실행 기록, Optuna 이력, 모델 상세와 비교에서 확인할 수 있습니다. 월별 학습셋과 모델·재검증의 `manifest.json`, MLflow 실행 정보에 `target_policy`, `target_policy_version`이 남고 B·C에는 `zero_rule`, `estimated_weight`도 남습니다. 이전 대전 기록 기반 결과는 A로 읽습니다.

학습·검증에 서로 다른 정책을 섞을 수 없고 저장 모델의 재검증도 동일한 정책을 사용합니다. A와 B·C는 표본이 달라질 수 있습니다. 비교 화면은 조건이 다른 실행의 점수를 개별 표시하며 공통 실기록 표본에 대한 재채점은 수행하지 않습니다.

#### 서울·대전 공통 월별 처리

화면과 Prefect는 [MonthlyPipeline](src/ai_backend/flows/monthly_pipeline.py)을 사용합니다. 지역, Drive 루트, 로컬 학습셋 루트, 피처 조합을 한 번 지정합니다. [MonthInputs](src/ai_backend/features/monthly_inputs.py)가 지역별 필수 입력과 선택 가능한 피처를 판정합니다.

| 단계 | 공통 처리 | 지역별 차이 |
| --- | --- | --- |
| `prepare` | 월별 필수 입력과 선택 피처 확인 | [서울 전처리](src/ai_backend/flows/seoul_preparation.py)는 10분 집계·최근 이용량·S-DoT를 준비할 수 있습니다. 대전은 정제된 타슈 전월 기준판과 기록 기반 정답이 필요합니다. |
| `generate` | 월별 피처·정답 생성. 재시도 시 입력 체크섬 대조 | 서울은 로컬 학습셋 루트, 대전은 그 아래 `regions/daejeon/`에 저장합니다. 화면은 기존 월을 덮어쓰지 않습니다. |
| `verify` | 지역·월·피처 조합, 파일 체크섬, 행 수와 품질 보고서 확인 | 지역 표시가 없는 기존 학습셋은 서울로 취급합니다. |
| `publish` | 검증한 학습셋 ID로 공유. 다른 버전은 덮어쓰지 않습니다. | 서울은 `training_sets/`, 대전은 `regions/daejeon/training_sets/`에 게시합니다. |

대전의 **데이터 목록·생성** 탭에서 만든 월별 학습셋은 로컬에 저장합니다. **워크플로우**에서 실행하면 품질 검사 후 공유 가능한 학습셋과 모델을 지역별 Drive 경로에 게시합니다.

#### 대전 워크플로우

120분 증강 A와 B·C는 생성 당시 전체 실적 명세의 해시와 함께 `target_receipt_scope`에 사용한 월의 집계 조건·출력 정보·적용 공백의 해시를 남깁니다. 전체 명세의 종료 월만 늘어난 경우 기존 학습에 쓰인 월과 파일 해시, 월 경계 입력과 공백 판정이 같으면 게시를 재개할 수 있습니다. 이 기록이 없는 이전 학습셋은 전체 명세 해시가 일치해야 합니다.

상단에서 **대전 → 워크플로우**를 선택하고 학습 월, 검증 시작·종료 월과 알고리즘을 입력합니다. 예를 들어 2025-06으로 학습하고 2025-07을 검증 시작·종료 월로 선택합니다. 월별 생성과 동일한 16개 피처 묶음에서 필요한 항목을 선택합니다.

- 미리 정제한 타슈 입력을 확인하고 월별 학습셋을 생성하거나 입력 버전이 같은 기존 학습셋을 재사용합니다. 품질 검사와 공유 후 선택한 시간에 맞춰 모델 2·4·6개를 학습하고, 검증 결과와 MLflow 기록을 확인해 모델을 게시합니다.
- 대전은 A·B·C 중 하나를 선택합니다. 서울 자동 정제, 서울 0건 판정표, 사용자 피처와 서울 재고 비교는 적용하지 않습니다. **Optuna 탐색 후 추천 설정으로 학습**을 켜면 지정한 검증 월에서 후보를 비교하고 최적 설정으로 구간별 모델을 다시 학습합니다.
- 대전 실행 기록은 기본 `data/workflows/regions/daejeon/` 아래에 저장합니다. 입력을 보완한 후 같은 지역의 **이어 실행**을 사용하세요. 공유 경로는 Drive의 `regions/daejeon/training_sets/`와 `regions/daejeon/models/`입니다.

```powershell
uv run --locked python -m ai_backend.flows.training_pipeline --region daejeon --drive-root "$drive" --train-months 2025-06 --validation-start 2025-07 --validation-end 2025-07
uv run --locked python -m ai_backend.flows.training_pipeline --region daejeon --resume "<워크플로우 ID>"
```

**구버전으로 롤백할 때** 대전을 지원하지 않는 버전에서는 대전 실행을 조회하거나 재개할 수 없습니다. 가능하면 검증과 Drive 게시를 먼저 완료하세요. 중단된 상태로 롤백해야 한다면 워크플로우 기록, 학습셋, 모델, 추적 기록을 원래 위치에 보존하세요. 대전을 지원하는 버전으로 돌아온 뒤 같은 지역과 실행 ID로 위의 `--resume` 명령을 실행합니다. 별도 작업 경로를 사용했다면 기존 `--workflow-dir`도 지정합니다.

대전 120분 정책 A는 월별 생성 시 `manifest.json`에 사전 생성본 사용(`target_mode=prebuilt`) 또는 60분 정답과 10분 실적을 이용한 증강(`augmented`)을 기록합니다. 재개 시 기존 월의 방식을 유지하고 이전 명세는 `source_versions`에서 판별합니다. 기존 월의 정답 파일, 월별 명세, 내부 ID 등 입력이 누락되거나 바뀌면 재사용하지 않습니다.

대전 120분 정책 A에서 **내부 ID 판본이 없는 기존 자료**는 유효한 120분 사전 생성본이 있으면 10분 실적 명세 없이도 자동 선택할 수 있습니다. 사전 생성본으로 고정한 실행도 증강 검사를 건너뜁니다.

내부 ID 판본과 60분 기준 정답이 있어 자동 선택 중 증강 가능 여부를 확인할 때나 증강 방식으로 재개할 때는 10분 실적의 `manifest.json`에 같은 Drive 안의 링크도 허용하지 않습니다. 연결 경로 오류가 나면 [10분 실적 명세 복구 방법](docs/storage-layout.md#연결-경로와-조회-실패)을 확인하세요. 별도의 보정 명세 `station_rekey_v1/manifest.json`은 같은 Drive 안의 유효한 명세 파일을 가리킬 수 있습니다.

사전 생성본의 최상위 명세는 새 월이 뒤에 추가될 때 전체 체크섬이 달라질 수 있습니다. 새 학습셋에는 `target_receipt_scope`로 기존 마지막 월과 해당 월에 적용한 기준의 해시를 남깁니다. 재개할 때는 시작 월이 같고 종료 월이 늘었으며 기존 월의 정답 항목, 생성 기준, 해당 월과 다음 달 첫 110분 중 같은 분할에 적용되는 공백이 같아야 합니다. 범위 기록이 없는 구버전 학습셋은 최상위 명세까지 원래 체크섬이 일치해야 재사용합니다.

재개할 때는 최초 실행의 내부 ID 설정과 입력 판본을 확인합니다. 모델 저장 후 게시가 중단된 동안 내부 ID를 새로 도입했다면 기존 실행을 그대로 재개하지 못할 수 있습니다. 기존 실행을 보존하고 변경된 입력으로 새 실행을 시작하세요.

#### 대전 학습 탭

지역을 **대전**으로 바꾸고 **학습** 탭에서 로컬 또는 공유 Drive의 피처 조합과 학습·검증 월을 선택합니다. 네 알고리즘의 기본 설정, 사용자 정의 설정과 Optuna 자동 튜닝을 지원합니다. 대전도 최대 예측 시간에 따라 2·4·6개 모델을 학습합니다. 120분은 0~30분, 30~60분, 60~120분에 대여와 반납을 하나씩 학습합니다. 서울의 정각 재고 검증은 대전에 적용하지 않습니다.

같은 탭을 새로고침하면 저장한 지역에서 여전히 사용 가능한 피처 조합과 학습·검증 월을 복원합니다. 사용자가 직접 지역을 전환하면 피처·월·설정과 제목·설명을 초기화합니다. 실행 중에는 시작한 지역의 모델 경로, 진행 표시와 실패 이력을 유지합니다.

#### 대전 모델 C 학습 CLI

120분 예측은 데이터 생성과 학습 모두 `--max-minutes 120`을 지정합니다. 생성 시 출력 루트 아래 `horizon-120m-v2/regions/daejeon/`에 저장합니다. 학습 시 `--dataset-dir`은 예측 시간 폴더까지 지정합니다. 아래 예시는 내부 ID v1과 정답 정책 C로 만든 기본 피처 조합입니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --region daejeon --max-minutes 120 --dataset-dir "data/training_sets/horizon-120m-v2" --profile features-base-id_v1-daejeon_c_v1 --train-months 2025-06 --validation-start 2025-07 --validation-end 2025-07 --algorithm lightgbm
```

Drive에서 읽을 경우 `regions/daejeon/training_sets/horizon-120m-v2/`를 사용합니다. 모델 공유 경로는 `regions/daejeon/models/horizon-120m-v2/<알고리즘>/<실행 ID>/`입니다. 이전 8개 모델 구성은 별도로 보존합니다.

로컬 `data/training_sets/regions/daejeon/features-base/`에 2025년 6월과 7월 학습셋이 있으면 다음 명령으로 6월을 학습하고 7월을 검증합니다. 다른 피처 조합은 `--profile`에 해당 폴더명을 지정합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --region daejeon --profile features-base --train-months 2025-06 --validation-start 2025-07 --validation-end 2025-07 --algorithm lightgbm
```

- `--region` 기본값은 `seoul`입니다. 두 지역 모두 `lightgbm`, `xgboost`, `catboost`, `random_forest`를 지원합니다. Drive의 대전 학습셋을 읽으려면 `--dataset-dir "$drive\regions\daejeon\training_sets"`를 추가합니다. 결과 공유는 `--drive-root "$drive"` 또는 `MODUTA_DRIVE_ROOT`로 설정하며 로컬 전용 결과는 게시하지 않습니다.
- 대전은 2025년 6월까지 학습하고 2025년 7~12월에 검증합니다. 2026년 1~6월은 독립 테스트용, 7월 이후는 예비 기간으로 남겨 둡니다. 기존 월별 manifest에 `split`이나 `gap_policy`가 없어도 읽을 수 있습니다. 생성 당시 분할 기준이 불확실하면 최신 정답과 학습셋을 다시 생성하세요.
- 구간별로 유효한 표본만 학습합니다. 120분 누적 오차는 세 구간 모두 실적이 있는 행에서 방향별로 합산해 계산합니다. 6월 30일 23시 30분에는 첫 30분의 정답만 학습에 사용할 수 있습니다. 대전은 대여·반납 MAE·MSE·RMSE를 계산하며 서울 정각 재고를 사용하지 않습니다.

#### 대전 모델 재검증과 독립 테스트

상단에서 **대전 → 성능 검증**을 선택합니다. 로컬과 공유 Drive에 저장된 대전 모델을 실행자별로 찾고, 모델을 선택한 뒤 같은 피처 조합의 학습셋 위치와 평가 종류를 지정합니다.

| 평가 종류 | 선택 가능 기간 | 용도 |
| --- | --- | --- |
| 일반 재검증 | 2025년 7~12월 | 기존 검증 결과를 다시 확인하거나 검증 기간을 바꿔 비교 |
| 독립 테스트 | 2026년 1~6월 | 학습과 모델 선택을 마친 뒤 성능 확인 |

시작 월부터 종료 월까지 모든 달의 학습셋이 필요합니다. 2026년 7월 이후는 예비 기간으로 제외합니다. 대전은 모델과 같은 정답 정책으로 대여·반납 오차를 계산하며 재고 비교는 서울에서만 표시합니다. 검증 실행마다 별도 평가 ID를 발급해 원본 모델과 연결하고 로컬 MLflow에 평가 지역과 사용한 데이터 버전을 남깁니다. 공유 가능한 평가 결과는 연결한 Drive의 `regions/daejeon/models/evaluations/<모델 식별자>/`에 게시합니다.

#### 학습 결과의 지역별 저장 위치

[지역별 경로 코드](src/ai_backend/features/regions.py)는 서울의 기존 위치를 유지합니다. 로컬에서는 용도별로 지정한 폴더 아래에 대전 폴더를 두고, 공유 Drive에서는 `bike-ai/regions/daejeon/` 아래에 용도별 폴더를 둡니다.

| 산출물 | 로컬 기본 루트 | 서울 Drive 경로 | 대전 Drive 경로 |
| --- | --- | --- | --- |
| 월별 학습셋 | `data/training_sets/` | `training_sets/` | `regions/daejeon/training_sets/` |
| 모델 | `data/models/model_c/` | `models/<알고리즘>/` | `regions/daejeon/models/<알고리즘>/` |
| 검증 결과 | 모델 루트 아래 `evaluations/<모델 식별자>/` | `models/evaluations/` | `regions/daejeon/models/evaluations/` |
| Optuna | `data/optuna/` | `tuning_studies/` | `regions/daejeon/tuning_studies/` |

예를 들어 대전 로컬 모델 경로는 `data/models/model_c/regions/daejeon/run-*/`입니다. Optuna의 SQLite는 로컬에 두고 완료한 Study만 Drive에 공유합니다. 공유할 지역은 모델·검증의 manifest와 Study의 지역 정보로 결정합니다. 지역 항목이 없는 기존 서울 기록은 그대로 읽습니다. 모델과 검증 결과를 다른 지역으로 복사해도 해당 지역의 목록에 표시되지 않습니다.

#### 대전 달력·기상·이용량 학습 피처 선택

대전은 전월 대여소 기준판과 예측 시각에서 대여소 ID, 격자 좌표, 요일, 10분 시간대를 가져옵니다. **데이터 목록·생성**과 **워크플로우**에서 다음 16개 묶음을 별도로 선택합니다. 기본값은 모두 해제입니다.

| 선택 ID | 학습에 들어가는 값 | 추가 열 |
|---|---|---:|
| `month`, `season`, `weekend`, `holidays` | 월, 계절, 주말, 공휴일 여부·이름·대체공휴일 여부 | 6 |
| `weather`, `precipitation`, `pressure` | 기온·1시간 강수량·습도·풍속, 강수형태, 대전 ASOS 133 해면기압 | 6 |
| `profile_avg`, `commute`, `profile_windows` | 평소 10분 대여·반납, 출퇴근 순유입, 0~30·30~60·60~90·60~120분 구간별 과거 평균 대여·반납·순유입 | 15 |
| `profile_quality` | 10분 및 위 네 구간의 표본 수와 추정 0건 비율 | 10 |
| `recent_usage` | 해당 대여소의 직전 10·30·60분 대여·반납 | 6 |
| `srtm_elevation`, `sd`, `od`, `dc` | 전월 위치 고도, 거리·이동·상관관계 이웃별 직전 이용량 | 19 |

기상은 공개 시차를 1시간으로 가정합니다. 07:00~07:50에 06시 관측을 쓰고 08:00부터 07시 관측을 씁니다. 격자 실황은 `observation_hourly_filled_v1`을 사용하고 해면기압은 900~1100 hPa 중 정상 또는 품질 플래그가 없는 값만 연결합니다.

대전의 **평소 이용량 B v2**는 월 시작 전 최대 56일의 같은 요일·시간대 기록과 V4 추정 0건을 사용합니다. 30분 평균에는 10분 세 칸이 모두 유효한 구간만 넣습니다. 60~120분 평균은 같은 과거 날짜의 연속 6칸을 합산한 뒤 표본별로 평균을 냅니다. 최근 실적과 이웃은 계속 기록 기준입니다. 정답 정책 A·B·C는 별도로 선택합니다. 최근 이용량과 이웃 3종을 운영에 쓰려면 예측 시각까지의 대여·반납을 제때 받을 수 있는지 확인하세요.

**타슈 평소 구간별 대여·반납·순유입량**은 0~30분, 30~60분, 60~90분, 60~120분의 평균 12열입니다. **타슈 평소 이용량 표본 수·추정 0건 비율**은 10분과 네 구간에 대해 10열을 별도로 제공합니다. 표본이 없으면 수는 0이고 평균과 비율은 결측입니다. 전체 16개 묶음을 선택하면 내부 ID를 포함해 모델 입력은 67열입니다. 평소 이용량 B v2를 쓰는 학습셋은 `features-dj3-…`에 생성합니다. 기존 `features-dj2-…`는 B v1로 표시합니다. 새 학습셋을 만들 때 기존 경로를 덮어쓰지 않습니다.

#### 대전 고도 및 SD·OD·DC 학습 피처 선택

DC 이력과 전월 이용량은 그달 말까지 12시간을 채운 도시 대여 공백만 제외합니다. 일반 집계와 내부 ID 재집계 모두 판정표와 시간별 명세의 `month_end_gaps`에 적용 구간을 남깁니다. 이전 집계에서 다음 달에야 확정된 공백이 발견되면 해당 월의 10분 판정표와 시간별 집계를 다시 생성한 뒤 DC 매핑을 갱신하세요.

1. 대전 월별 생성 코드가 있는 버전으로 대시보드를 시작하고 **데이터 목록·생성 → 지역 → 대전 → 생성할 월**을 선택합니다. 전월 타슈 대여소 기준정보와 해당 월의 기록 기반 모델 C 정답이 필요합니다.
2. **사용 가능 입력**에서 필요한 항목을 체크하고 **월별 데이터셋 생성**을 누릅니다. 예를 들어 고도와 SD·OD·DC를 선택하면 고도 1열과 이웃 묶음별 직전 10·30·60분 대여·반납 합계 6열씩 총 19열이 추가됩니다.
3. **보유 데이터 → 학습**에서 결과와 결측률을 확인합니다. 출력은 예측 시간별로 분리합니다. 120분은 `data/training_sets/horizon-120m-v2/regions/daejeon/`, 기본 60분은 `data/training_sets/regions/daejeon/` 아래에 조합별로 저장합니다. 내부 ID v1 적용 시 정답 A에서 고도와 이웃 3종만 선택하면 `features-srtm_elevation-sd-od-dc-id_v1/YYYY-MM/`, 기본 입력은 `features-base-id_v1/YYYY-MM/`입니다. 긴 조합은 Windows 경로 길이를 줄이기 위해 `features-dj1-…`로 저장합니다. 실제 피처 ID는 `manifest.json`의 `feature_groups`에서 확인합니다. 팀원도 같은 [월별 처리 코드](src/ai_backend/features/daejeon_monthly.py)와 대전 등록 설정이 필요합니다.

대전 공유 폴더 `regions/daejeon/processed/bike/` 아래의 `station_identity_v1/` 및 `station_rekey_v1/`을 함께 사용합니다. 전월 기준판의 `model_station_id`를 학습 범주로 넣고 원본 `station_no`는 시각과 함께 정답을 연결할 때 사용합니다. 보정본 manifest에 있는 월·자료는 보정본으로 읽고 그 외에는 기존 자료를 읽습니다. 두 폴더가 모두 없는 이전 환경에서는 원본 번호를 사용합니다. 기존 학습셋은 유지되므로 새 ID를 적용하려면 월별 학습셋을 다시 생성합니다.

[내부 ID 재정제 모듈](src/ai_backend/preprocessing/daejeon_rekey.py)은 2022-08~2026-10 기준판에서 2025년 3~4월의 번호 변경을 처리합니다. 월별 학습셋을 만들 때는 재실행할 필요가 없습니다. 재현하려면 `$hourlyTrain`과 `$hourlyLater`에 DC용 시간 집계 폴더 두 곳을 지정하고 작업·출력에는 새 로컬 경로를 사용합니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_rekey `
  --identity "$bike/station_identity_v1/station_identity.parquet" `
  --trips "$bike/rental_10min" --raw "$drive/regions/daejeon/raw/bike/rental_history" `
  --hourly-roots $hourlyTrain $hourlyLater `
  --work data/rekey_work --out data/rekey_output/station_rekey_v1
```

고도만 추가하려면 CLI에서 `--features srtm_elevation`을 지정합니다. 예를 들어 2025년 4월은 3월 대여소 번호·좌표와 일치하고 4월 1일부터 적용되는 정제 고도를 사용합니다. 좌표가 없으면 NULL을 유지합니다. 원본 ZIP, 대여소 기준판, 정제본과 검증 기록이 일치하지 않거나 사용 가능한 고도가 한 건도 없으면 고도 선택을 차단합니다.

| 선택 항목 | 이웃 선정 기준 | 10분 대여량 열 |
| --- | --- | --- |
| SD | 전월 좌표 기준 1km 이내 가까운 10곳까지 | `sd_rental_sum_10m` |
| OD | 직전 최대 12개월에 완료된 양방향 이동량 상위 10곳까지 | `od_rental_sum_10m` |
| DC 19번 | 대여·반납 각각 공통 168시간 이상, 상관계수 0.5 이상인 상위 10곳까지 | `dc_rental_sum_10m` |

각 방식에서 해당 구간을 관측한 이웃만 합산합니다. 관측한 0건은 유지하고 관측한 이웃이 없으면 NULL입니다. 2022-09는 DC 이웃이 없어 DC 6개 열이 모두 NULL입니다. CLI에서도 아래 명령의 `--features` 뒤에 원하는 항목만 지정합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset `
    --drive-root "$drive" --region daejeon --month 2025-04 --features srtm_elevation sd od dc
```

#### 미등록 파일에서 사용자 피처 만들기

1. 상단에서 지역을 고른 뒤 **보유 데이터**에서 미등록 자료를 선택하고 **사용자 피처 만들기**를 엽니다. UTF-8 CSV·CSV.GZ 또는 Parquet에서 같은 형식의 파일을 고릅니다.
2. 대여소 번호, 기상 격자 또는 전체 대여소 공통 중 연결 기준을 고릅니다. 실제 공개·이용 가능 시각 열, 수치 열과 값의 최대 유지 시간을 지정하고 저장합니다.
3. 월을 고르면 **사용 가능 입력**에서 피처 묶음을 선택할 수 있습니다. **워크플로우 → 추가 피처**에서도 선택할 수 있습니다.

공유 Drive의 `regions/<지역>/config/custom_features/`에 묶음별 JSON을 저장합니다. **등록한 사용자 피처**에서 해당 지역의 묶음을 조회할 수 있습니다. 정의에는 Drive 기준 상대 경로를 기록합니다. 서울 학습셋에는 예측 시각까지 공개된 최신 값이 유지 시간 안에 있으면 붙이고, 값이 없으면 `NULL`입니다. 같은 키·시각의 행이 중복되면 학습셋 생성 중 오류를 표시합니다. 월별 manifest에는 사용한 피처 정의, 출력 열, 정의와 원본의 체크섬을 함께 기록합니다. 다른 PC에서는 같은 Drive를 연결하고 목록을 새로고침하면 됩니다.

전국 API의 `page_*.json.gz`는 지역에 맞는 열과 결합 키를 갖춘 표로 정제한 뒤 등록합니다. CLI에서는 생성·워크플로우 명령의 `--features`에 JSON 파일명 확장자를 뺀 `custom_...` ID를 지정할 수 있습니다.

#### 월별 학습셋 생성

서울 **데이터 목록·생성**에서 월을 고른 뒤 **정답에 추정 0건 포함**을 선택할 수 있습니다. 기본값은 해제입니다. **워크플로우 실행**에서는 **학습·검증 정답에 추정 0건 포함**으로 요청한 모든 월에 같은 기준을 적용합니다.

- 해제하면 기존 기준을 유지합니다. 운영·수집 근거 두 파일이 있으면 확인 구간을 사용하고, 없으면 10분 집계에 기록된 거래만 사용합니다.
- 선택하면 기록된 거래와 [판정표 v1](#서울-10분-이용량과-0건-판정)의 `confirmed_zero`, `estimated_zero`를 합칩니다. `unknown`은 결측입니다. 0~30분과 30~60분은 각각 연속 3칸, 60~120분은 연속 6칸이 채워져야 대여·반납 정답을 만듭니다. 이후 관측을 사용한 판정은 피처에 반영하지 않습니다.
- 월말에 다음 달 실적을 사용하면 그달 판정표도 필요합니다. 최대 예측 시간이 30·60·120분이면 다음 달 첫 20·50·110분까지 확인합니다. 다음 달 집계 자체가 없으면 자료가 부족한 구간의 정답은 결측으로 둡니다. 판정표가 없거나 정답에 쓰는 입력 버전과 다르면 생성을 중단합니다.
- 선택한 결과는 `features-<조합>-estimated_zero_v2/YYYY-MM/`에 저장합니다. 10분 판정표는 v1을 계속 사용합니다. 기존 추정 포함 v1 학습셋과 실행 이력은 보존합니다. 원격 목록에서 v1을 제외하고 새 요청을 차단합니다. v1 모델의 독립 테스트는 지원을 종료했습니다. 선택한 월을 v2로 재생성하고 다시 학습한 모델로 독립 테스트를 진행하세요. 폴더명만 바꾸면 정답의 기간 경계 정보가 없어 사용할 수 없습니다. 기록 기반 학습셋은 그대로 사용할 수 있습니다. 120분 추정 포함본은 `horizon-120m-v2/features-<조합>-estimated_zero_v2/YYYY-MM/`에 생성합니다. 기존 60분 v2를 확장할 때 첫 두 구간의 마지막 추정 시각도 대조합니다.
- v2의 `targets.parquet`는 선택한 구간별 마지막 추정 칸 시작 시각을 기록합니다. 최대 120분이면 `last_estimate_0_30`, `last_estimate_30_60`, `last_estimate_60_120` 세 열입니다. 학습 입력에는 들어가지 않습니다. 판정표가 최대 4주 뒤까지 참고하므로 학습·검증·테스트 준비 시 이 시각에 28일을 더한 값이 해당 분할의 종료 경계 이상이면 해당 구간의 대여·반납 정답 두 개만 제외합니다. 실측이나 확인된 0건만 있는 구간에는 이 제한이 없습니다. 예를 들어 7월 1일 검증 시작 시 6월 3일 00시 이후 추정 칸이 들어간 학습 정답은 빠집니다. 실제로 참조한 날짜를 알 수 없어 보수적으로 제외합니다. 월별 품질 검사와 학습 시 유효 건수가 다를 수 있습니다.
- 한 실행의 학습·검증 월에는 같은 정답 기준을 사용합니다. 서로 다른 기준의 성능은 동일한 실측 키에서 별도로 비교합니다. [서울 모델 C 실행 목록](seoul-training-tests.md)에 기간과 판정 기준을 정리했습니다. 재고 평가 결과에는 반올림 전 절대오차 1대·2대 이내 비율(`within_1_pct`, `within_2_pct`)을 백분율로 저장합니다. 이전 보고서에 없는 값은 미산출입니다.

월별 CLI와 Prefect CLI에서는 `--include-estimated-zeros`를 추가합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-07 --features month season weekend --include-estimated-zeros
```

**월별 데이터셋 생성**을 누르면 입력 확인, 피처 생성, 정답 생성, 품질 검사, 파일 저장 단계가 표시됩니다. 중복 또는 유효하지 않은 대여소·10분 시각 키가 있거나 입력과 연결할 수 있는 유효한 정답이 하나도 없으면 생성을 중단합니다. 성공한 결과는 `data/training_sets/features-<조합>/YYYY-MM/` 아래에 네 파일로 저장하고, 같은 조합·월 경로로 `bike-ai/training_sets/`에 공유합니다.

| 파일 | 내용 |
| --- | --- |
| `features.parquet` | 대여소·10분 예측 시각별 피처 |
| `targets.parquet` | 선택한 정답 기준을 적용한 구간별 대여·반납량 |
| `manifest.json` | 학습셋 ID, 피처 조합, 최대 예측 시간(`max_minutes`), 정답 열(`target_columns`), 정답 기준(`target_basis`), 추정 0건 포함 여부, 생성 코드의 Git 커밋과 변경 여부, 입력 파일 경로와 SHA-256 |
| `quality.json` | 피처 또는 유효 정답이 없는 날짜, 피처별 결측률, 정답별 유효 행 수와 전체 피처 행 대비 확보율 |

보유 목록에서 생성된 학습셋을 선택하면 품질과 입력 버전을 확인할 수 있습니다. 이미 만든 로컬 학습셋을 공유하거나 자동 공유를 다시 시도하려면 상세 화면에서 **Drive에 공유**를 누릅니다. 같은 조합·월에 다른 공유본이 있으면 기존 공유본과 로컬 결과를 보존하고 오류를 표시합니다. CLI에서는 `uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "<경로>" --month 2024-05 --features weather subway events`로 실행합니다. CLI에서 공유 Drive에 직접 저장하려면 `--output-dir`로 `bike-ai/training_sets` 경로를 지정합니다.

`--features`를 생략하면 서울 기본 조합은 `features-holidays-weather-precipitation-wx2/YYYY-MM/`에 생성합니다. 강수형태 원본이 없는 달에는 해당 열을 NULL로 유지하고 명세의 `missing_optional_groups`에 기록합니다. 예전 버전의 월별 폴더는 그대로 조회할 수 있습니다. `--features`만 넣으면 필수 입력과 기본 달력 피처로 생성합니다.

**월별 정답 생성 CLI의 예측 시간**

`--max-minutes`는 30·60·120 중 하나입니다. CLI에서 생략하면 60분으로 실행하며 기존 경로와 열 이름을 유지합니다. 웹의 첫 선택과 맞추려면 `--max-minutes 120`을 지정합니다. 120분이면 0~30분, 30~60분, 60~120분 대여량과 반납량을 각각 저장합니다. 세 구간 중 한 구간에 10분 실적이 부족하면 해당 구간만 결측으로 둡니다. 예를 들어 23:50 기준 마지막 구간에는 다음 날 00:50부터 01:40까지 시작하는 10분 실적 6칸이 필요합니다.

서울에서 기본 피처로 120분 정답을 포함한 월을 새로 생성하는 예시입니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --max-minutes 120 --features
```

대전은 먼저 같은 예측 시간으로 정답을 생성합니다. 60분은 `model_c_recorded_v1`, 그 외에는 폴더명에 `_30m`·`_120m-v2`를 붙입니다. 첫 명령은 지정한 실적의 전체 기간을 새 폴더에 만듭니다. 이미 생성된 정답이 있으면 두 번째 명령만 실행합니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_targets --trips "$bike/rental_10min" --max-minutes 120 --output "$bike/targets/model_c_recorded_v1_120m-v2"
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --region daejeon --month 2024-05 --max-minutes 120 --features
```

60분 외의 결과는 출력 루트 아래 `horizon-30m/` 또는 `horizon-120m-v2/`에 분리합니다. 위 예시의 월별 출력은 서울 `data/training_sets/horizon-120m-v2/features-base/2024-05/`, 대전 `data/training_sets/horizon-120m-v2/regions/daejeon/features-base/2024-05/`입니다. 기존 월별 파일을 교체하지 않습니다.

**기존 60분 학습셋의 정답만 확장하기**

이미 생성한 월별 학습셋이 있다면 [upgrade_targets.py](src/ai_backend/features/upgrade_targets.py)로 피처 계산을 생략할 수 있습니다. 아래 명령은 서울의 기존 두 달을 120분으로 확장합니다. `--source-dir`에는 `features.parquet`, `targets.parquet`, `manifest.json`이 들어 있는 월 폴더를 한 개 이상 지정합니다.

```powershell
$base = "data/training_sets/features-base"
uv run --locked python -m ai_backend.features.upgrade_targets `
    --drive-root "$drive" --source-dir "$base/2024-05" "$base/2024-06" `
    --output-dir "data/training_sets" --max-minutes 120
```

- 서울은 원본의 실적 기록·운영 및 수집 확인·추정 0건 기준을 유지합니다. 대전은 원본 폴더를 `data/training_sets/regions/daejeon/features-base/2024-05`와 같이 지정합니다. 위에서 설명한 대전 확장 정답을 먼저 준비하세요.
- `--max-minutes`는 120으로 고정됩니다. 새 월 폴더는 위의 월별 생성과 동일한 경로에 만듭니다. 피처 파일을 독립적으로 복사하므로 원본 피처 크기만큼 저장 공간이 추가로 필요합니다.
- 원본 학습셋 ID와 정답 기준이 필요합니다. 예측 시간 기록이 없는 이전 학습셋도 60분 정답 열과 체크섬이 일치하면 사용할 수 있습니다. 이전 60분 정답을 대여소·시각별로 대조하며, 추가 구간에만 유효한 정답이 있는 행도 보존합니다.
- 새 `manifest.json`의 `target_upgrade`에 부모 학습셋 ID와 피처·정답 해시를 기록하고 `quality.json`을 다시 계산합니다. 기존 결과가 있거나 입력 판본이 달라지면 해당 월에서 중단합니다. 앞서 완료한 월은 유지되므로 재실행할 때는 남은 월만 지정합니다.

서울 **데이터 목록·생성 → 사용 가능 입력**에서 월·계절·주말 여부·거치대 수를 각각 선택할 수 있습니다. 월(`month_of_year`, 1~12)과 계절(`season`, 봄 1·여름 2·가을 3·겨울 4)은 예측 시각(KST)에서 계산합니다. 봄은 3~5월, 여름은 6~8월, 가을은 9~11월, 겨울은 12~2월입니다. 주말 여부(`is_weekend`)는 공휴일과 독립적으로 토·일요일에만 참입니다.

거치대 수(`rack_count`)는 기준판을 추가할 때 아래 첫 명령으로 한 번 정제합니다. 기존 정제본을 갱신할 때는 첫 명령에 `--overwrite`를 붙입니다. 단일 운영 방식은 해당 LCD 또는 QR 열을 사용하고, 두 방식이 함께 명시되고 두 수량이 있으면 합산합니다. 월별 생성 시 대여소 번호·기준월·게시일이 일치하는 값만 붙이고, 누락된 수량은 결측으로 둡니다. 두 번째 명령은 네 항목을 모두 선택하는 예시입니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.station_capacity --drive-root "$drive"
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --features month season weekend capacity
```

서울·대전에서 국토지리정보원 공개 DEM 정제를 종료했습니다. 기존 국내 DEM 원본과 고도 파생 자료, 학습셋·모델·검증·튜닝 결과는 계속 공유를 차단합니다.

**평소 대여량·평소 반납량·출퇴근 순유입량**은 서울의 월별 정제본을 만든 후 각각 선택합니다. 파일명은 피처를 적용할 월입니다. 해당 월 1일 00시(KST) 직전 최대 56일만 집계하고 월 안에서는 값을 고정합니다. 2022년 1월부터 자료가 있으면 2월은 1월 자료만, 3월부터는 56일을 사용합니다.

| 선택 항목 | 계산 방법 |
| --- | --- |
| 평소 대여량 · `avg_rental_10min` | 같은 대여소·요일·10분 구간의 관측 대여량 평균입니다. 월요일 07:10에는 과거 월요일 07:10 이상 07:20 미만을 사용합니다. |
| 평소 반납량 · `avg_return_10min` | 같은 조건의 관측 반납량 평균입니다. |
| 출퇴근 순유입량 · `commute_net_inflow` | 월~금 같은 요일의 07~09시와 17~19시를 따로 집계합니다. 해당 시간대의 반납 합계에서 대여 합계를 빼고 관측된 10분 구간 수로 나눕니다. 공휴일도 요일 기준이며 관측이 있는 출퇴근 외 구간은 0입니다. |

대여소·요일·10분 구간에 과거 표본이 없으면 세 값 모두 결측입니다. 정제본의 `sample_count`는 해당 10분 구간의 표본 수입니다. 운영·수집 근거가 둘 다 있으면 확인된 구간만 사용하고 그 안의 빈 칸은 0건으로 처리합니다. 근거가 없으면 기록된 구간만 사용하므로 저이용 대여소의 평균이 높게 추정될 수 있습니다. 근거 추가 또는 과거 집계 수정 후에는 영향을 받는 적용 월을 `--overwrite`로 다시 정제합니다. 입력 경로·체크섬, 기간과 집계 기준은 Parquet 메타데이터와 학습셋 manifest의 `rental_profile`에 기록됩니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_profile --drive-root "$drive" --from-month 2022-02 --to-month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --features month season weekend capacity usual_rentals usual_returns commute
```

**서울 P-F · 평소 10분 대여·반납량 (8·16주 가중평균)** (`usual_pf`)

**데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 P-F를 체크하면 [P-F 정제 모듈](src/ai_backend/preprocessing/rental_profile_pf.py)이 월별 생성 중 `pf_avg_rental_10min`과 `pf_avg_return_10min`을 계산합니다. 두 값은 해당 시각부터 10분간의 평소 이용 건수입니다. 기존 평소 대여량·반납량, 출퇴근 순유입량, T4와 독립적으로 선택합니다. 기본값은 해제입니다.

- 입력은 `processed/bike/seoul/rental_10min/YYYY-MM.parquet`의 적용 월 시작 전 최대 112일입니다. 별도 정제본을 미리 생성할 필요가 없습니다. 최초 보유 월부터 전월까지 연속된 파일이 필요합니다. 과거 거래가 없는 최초 월에는 선택할 수 없습니다.
- 월요일 08:10은 최근 8주 월요일 08:10의 대여·반납 기록에 월~금 08:00·08:10·08:20 기록을 보완합니다. 중복을 뺀 추가 기록이 3칸 미만이면 추가 표본 범위를 16주로 넓힙니다. 토·일은 주말끼리 계산하며 자정을 넘기지 않습니다.
- 동일 요일·시각의 합계와 표본 수를 S, n으로 두고 추가 표본의 평균을 B, 가중치를 k = min(추가 표본 수, 3)으로 둡니다. 두 방향별 평균은 (S + k × B) / (n + k)입니다. 추가 표본만 있으면 B를 쓰고 두 표본 모두 없으면 NULL입니다. 대여·반납 중 한쪽만 거래가 있어도 한 칸으로 셉니다. 양쪽 모두 0인 칸과 정답용 추정 0건은 제외합니다.
- `manifest.json`의 `usual_pf`에 이력 범위와 기준이 남고 `source_versions`에 입력 파일별 체크섬이 남습니다. 아래 명령은 P-F와 T4를 함께 사용합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features usual_pf recent_t4
```

**직전 이용량 6개**는 서울의 10분 집계만으로 정제할 수 있습니다. 데이터 목록·생성 화면에서 기간과 대여·반납 방향별로 각각 선택합니다. Prefect 워크플로우에서 누락 자료 정제를 켜면 선택 월의 직전 이용량 파일이 없을 때 생성합니다.

| 08:30 예측 시 집계 구간(KST, 종료 시각 제외) | 대여량 | 반납량 |
| --- | --- | --- |
| 08:20~08:30 | `rental_last_10m` | `return_last_10m` |
| 08:00~08:30 | `rental_last_30m` | `return_last_30m` |
| 07:30~08:30 | `rental_last_60m` | `return_last_60m` |

각 구간에 필요한 1·3·6칸이 모두 관측돼야 합계를 계산합니다. 정답 생성과 동일하게 운영·수집이 둘 다 확인된 빈 칸만 0건입니다. 직전 10분이 미확인이면 정제본은 해당 행을 생략하고, 학습셋에는 시각을 유지하며 최근 이용량을 결측으로 둡니다. 월초는 전월 마지막 한 시간을 이어 읽습니다. 전월 파일이 없다면 당월 관측이 충분해진 시각부터 값을 제공합니다. 원본 집계나 근거가 갱신되면 해당 월과 영향을 받는 다음 달을 `--overwrite`로 다시 정제합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.recent_usage --drive-root "$drive" --from-month 2022-01 --to-month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --features rental10 return10 rental30 return30 rental60 return60
```

과거 학습은 10분 구간이 끝나는 즉시 해당 실적을 사용할 수 있다고 가정합니다. 실제 예측에서 이 피처를 쓰려면 대여·반납 이벤트의 수신 지연과 수집 완료 여부를 확인해야 합니다. 실시간 연동 전에 운영할 모델은 해당 항목을 해제하고 학습합니다.

**서울 T4 · 기록된 이용량과 거래 발생 구간 수** (`recent_t4`)

**데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 T4 한 항목을 선택하면 [T4 정제 코드](src/ai_backend/preprocessing/recent_usage_t4.py)가 월별 생성 중 9개 열을 계산합니다. 전월 마지막 1시간과 당월 `rental_10min`에서 직접 읽으므로 별도의 `recent_usage` 생성 명령이 필요하지 않습니다. 전월 파일이 없으면 당월 기록만 사용하고 `manifest.json`의 `recent_t4.previous_month_available`에 false를 기록합니다.

| 08:00 예측 시 구간(KST, 끝 제외) | 기록된 대여 합계 | 기록된 반납 합계 | 거래가 발생한 10분 칸 수 |
| --- | --- | --- | --- |
| 07:50~08:00 | `recorded_rental_last_10m` | `recorded_return_last_10m` | `recorded_slots_10m` (0~1) |
| 07:30~08:00 | `recorded_rental_last_30m` | `recorded_return_last_30m` | `recorded_slots_30m` (0~3) |
| 07:00~08:00 | `recorded_rental_last_60m` | `recorded_return_last_60m` | `recorded_slots_60m` (0~6) |

대여나 반납이 한 건이라도 있으면 한 칸입니다. 반납 2건만 기록된 한 칸이 전부라면 대여 0, 반납 2, 칸 수 1입니다. 거래 기록이 전혀 없으면 두 합계는 NULL, 칸 수는 0입니다. 수집 누락 여부는 이 수치만으로 판단할 수 없습니다. 정답의 추정 0건 옵션과 독립적이며 기존 직전 이용량 및 SD·OD·DC의 계산 규칙을 유지합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features recent_t4
```

**서울 N-D · 이웃 이용량과 참여·매핑 수**

대시보드를 재시작하고 **데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 N-D 항목을 선택합니다. [N-D 정제 모듈](src/ai_backend/preprocessing/neighbor_usage_nd.py)이 월별 생성 시 기존 매핑과 `processed/bike/seoul/rental_10min/`의 전월 말·당월 실적을 결합합니다. 별도로 이웃 이용량 파일을 만들거나 자기 대여소 T4를 선택할 필요가 없습니다. 전월 파일이 없으면 월초 첫 1시간은 당월 기록만 사용합니다.

| 선택 ID | 이웃 목록 | 대여·반납 합계 | 참여 이웃 수 | 전체 매핑 수 | 추가 열 |
| --- | --- | ---: | ---: | ---: | ---: |
| `nd_sd` | 예측일 기준 가까운 대여소 | 6 | 3 | 1 | 10 |
| `nd_od` | 월별 이동량 상위 대여소 | 6 | 3 | 1 | 10 |
| `nd_dc` | 월별 수요 상관 이웃, 대여·반납 각각 선정 | 6 | 6 | 2 | 14 |

예를 들어 08:00의 `nd_sd_rental_sum_30m`은 07:30 이상 08:00 미만에 기록된 SD 이웃의 대여 건수를 더합니다. 이 시간에 대여 또는 반납이 한 번이라도 기록된 곳은 `nd_sd_active_neighbors_30m`에 한 곳으로 셉니다. `nd_sd_mapped_neighbors`는 거래와 무관하게 선정된 전체 이웃 수입니다. DC의 참여 수는 각 방향의 이웃 목록 안에서 같은 기준으로 셉니다.

| 상황 | 전체 매핑 수 | 참여 수 | 대여 합계 |
| --- | ---: | ---: | ---: |
| 매핑 없음 | 0 | 0 | NULL |
| 이웃 5곳 모두 기록 없음 | 5 | 0 | NULL |
| 5곳 중 2곳에서 반납만 기록 | 5 | 2 | 0 |

미기록 칸에 추정 0건을 넣지 않습니다. 기존 `sd`·`od`·`dc`와 함께 선택해도 열 이름이 구분됩니다. `manifest.json`의 `neighbor_nd`에서 선택 방식·월초 이력 여부를, `quality.json`의 `neighbor_coverage`에서 합계별 전체 매핑 수와 참여 수의 월간 합을 확인합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features nd_sd nd_od nd_dc
```

**서울 기존 이웃 이용량 18개**는 같은 화면에서 방식별로 선택합니다. 각 방식은 직전 10·30·60분의 대여량·반납량 합계 6개를 추가합니다. 대여소 자체의 직전 이용량을 따로 선택할 필요는 없습니다.

| 선택 ID | 이웃 선정 방식 | 입력 파일 (`processed/bike/seoul/` 기준) |
| --- | --- | --- |
| `sd` | 예측일에 적용 중인 기준판에서 1km 내 가까운 10곳까지. 월중 변경도 반영 | `mappings/sd/{기준판 월}.parquet` |
| `od` | 월초에 확정한 양방향 이동량 상위 10곳까지 | `mappings/od/{적용 월}.parquet` |
| `dc` | 월초에 확정한 방향별 상관관계 상위 10곳까지. 대여 이웃은 대여량에, 반납 이웃은 반납량에 사용 | `mappings/dc/{적용 월}/neighbors.parquet`과 월별 `manifest.json` |

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features sd od dc
```

[이웃 이용량 계산](src/ai_backend/features/neighbor_usage.py)은 기본 매핑(`is_default`)과 `features/recent_usage/{적용 월}.parquet`의 같은 예측 시각을 결합합니다. 예를 들어 08:30의 `sd_rental_sum_30m`은 거리 이웃 중 08:00 이상 08:30 미만의 세 칸이 모두 관측된 대여소의 대여 건수를 더합니다. 관측된 0건은 유지합니다. 이웃이 없거나 해당 구간을 관측한 곳이 하나도 없으면 `NULL`입니다. 60분은 연속 6칸이 필요해 결측률이 높을 수 있습니다. DC 매핑용 추정 0건과 정답의 추정 0건 설정은 직전 이용량에 사용하지 않습니다.

월별 `features.parquet`에 선택한 열만 저장합니다. `quality.json`의 `feature_missing`은 결측률, `neighbor_coverage`는 피처별 전체 합산 대상 수와 실제 관측 수를 보여줍니다. 두 수의 단위는 월간 이웃 연결 × 예측 시각입니다. 현재 공유 자료 기준 2022년 1월은 OD·DC 선행 이력이 없으며 2월 DC는 빈 매핑이라 6개 값이 모두 결측입니다.

대여소 기준판은 기준월 시작일과 게시 다음 날 중 늦은 날부터 사용합니다. 시간별 실황은 1시간 뒤부터 입력으로 사용합니다. 교통 피처는 선택한 월 시작 직전 56일의 같은 요일·시간대 평균입니다. 행사 피처는 행사일이 확인된 주변 일정의 당일 개수를 집계합니다. 일정 보관본은 당시 공개 시점 이력이 없어, 행사 피처를 사용한 평가에는 그 제약이 있습니다.

서울에서 **격자 날씨 실황**, **강수형태**, **서울 해면기압**을 선택하면 [정제 코드](src/ai_backend/preprocessing/seoul_weather.py)가 월별 생성 중 자동으로 적용됩니다. 별도 실행이나 Drive 입력 파일 변경은 필요 없습니다. 07:40 예측에는 06시 관측을 사용하며, 직전 실황은 05시 원본 한 번만 허용합니다. 월초 첫 예측을 위해 전월 말 22시부터 읽습니다.

| 항목 | 결측일 때 첫 후보 | 다음 후보 |
| --- | --- | --- |
| 기온·1시간 강수량 | 같은 시각 상하좌우 유효값의 중앙값 | 같은 격자의 직전 실황 |
| 강수형태 | 같은 시각 상하좌우 최빈 코드. 동률이면 작은 코드 | 같은 격자의 직전 실황 |
| 습도·풍속 | 같은 격자의 직전 실황 | 같은 시각 상하좌우 유효값의 중앙값 |
| 서울 해면기압 | 서울 108번 관측소의 직전 유효 정각 값(최대 1시간 전) | 없음 |

유효한 0은 유지합니다. 기온 −40~50°C, 강수량 0~200mm, 습도 0~100%, 풍속 0~60m/s, 강수형태 정수 0~4를 이번 서울 자료의 검사 범위로 사용합니다. 32개 격자가 동시에 −1°C이고 나머지 실황 3개 열이 모두 비면 기온도 결측으로 봅니다. 단독 −1°C와 검토 중인 코드 4는 유지합니다. 대체 후보가 없으면 NULL입니다. 보완한 값은 다른 결측의 입력으로 쓰지 않습니다.

북부 미수집 (59,129)는 (59,128)을, (60,129)는 (60,128)과 (61,129) 중 대여소 좌표에 가까운 격자를 사용합니다. 원래 격자에서 빠진 항목에 한해 고정 후보의 동시각 원본, 직전 정각 원본 순으로 확인합니다. 좌표가 없거나 원래 격자와 일치하지 않으면 고정 후보를 적용하지 않습니다.

기존 학습 열과 `nx`·`ny`는 유지합니다. `manifest.json`의 `weather_fallback.hourly`에는 격자별 보완 시각·항목·방법·출처와 범위 검사 건수가, `stations`에는 북부 고정 후보와 열별 보완 시간 수가 남습니다. `pressure_previous_hours`는 직전 기압을 사용한 대상 관측 시각입니다. 시각은 KST입니다. 기존 파일에는 소급 적용되지 않으므로 이전 결과를 보존하고 새 출력 폴더에 다시 생성하세요. Prefect는 정책이 다른 기존 학습셋을 재사용하지 않습니다.

월별 정답은 0~30분, 30~60분마다 10분 실적 3칸을 합산하고 60~120분은 연속 6칸을 합산합니다. 공유 Drive의 `processed/bike/seoul/features/`에 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`이 모두 있으면 [운영·수집 구간](#10분-이용량과-학습-정답)과 10분 집계 월 파일을 사용합니다. 두 근거로 확인된 빈 구간은 0건으로 채우고 미확인 구간은 결측으로 둡니다. 근거 파일이 빠져 있으면 집계에 실제로 기록된 구간만 사용합니다. 다음 달 집계 파일이 있으면 말일의 정답을 만들 때 다음 달 첫 50분(최대 120분 설정은 110분)까지 확인합니다. 기존 월별 학습셋을 다시 만들려면 다른 출력 폴더를 지정합니다.

**학습** 탭에서 모델 C 한 번의 학습을 실행합니다. 상단 **최대 예측 시간**은 월별 생성과 학습에 함께 적용됩니다. 워크플로우와 원격 학습 요청은 각각 별도로 선택합니다. 세 화면 모두 처음에는 **120분 · 모델 6개**가 선택됩니다. 기존 60분 학습셋을 쓰려면 **60분 · 모델 4개**로 전환하세요.

로컬 및 원격 학습 화면은 같은 탭을 새로고침하면 저장한 예측 시간을 복원합니다. 예측 시간 항목이 없던 이전 탭은 60분으로 엽니다.

| 최대 예측 시간 | 모델 수 | 누적 이용량 평가 | 실측 재고 평가 |
| --- | ---: | --- | --- |
| 30분 | 2 | 30분 | 없음 |
| 60분 | 4 | 30·60분 | 60분 |
| 120분 (웹 기본값) | 6 | 30·60·120분 | 60·120분 |

이전 월별 학습셋과 모델은 예측 시간 기록이 없으면 60분으로 읽습니다. 다른 시간을 선택하면 해당 시간의 월별 출력만 표시됩니다. 로컬 대시보드는 서울과 대전 모두 월별 생성·지도학습·성능 검증·워크플로우를 지원합니다. 원격 대전 실행은 지원하지 않습니다.

120분을 선택하면 행마다 세 구간의 대여 예측을 합쳐 120분 대여량을 구합니다. 반납도 같은 방식입니다. 관측된 세 구간 전부가 있어야 누적 오차에 반영합니다. 예를 들어 월 경계에서 마지막 구간의 정답만 빠진 행은 60분까지 평가할 수 있습니다. 누적 오차는 행별 합계와 실적의 차이로 계산합니다. 구간별 오차는 성능 검증의 개별 타깃 열에서 확인합니다.

**기존 실험 파일 처리**
이전 8개 모델 실험의 `horizon-120m/`은 그대로 보관합니다. 해당 폴더를 새 이름으로 바꾸면 정답 열이 맞지 않습니다. 기존 60분 월별 학습셋에서 `upgrade_targets`로 확장하거나 원본에서 새로 생성하세요. 60~120분 정답 열은 `target_rental_60_120`과 `target_return_60_120`입니다. 기존 90분 및 8개 모델용 120분 실행·Study는 새 구성으로 재개하지 않습니다.

Optuna의 120분 Trial 한 번은 6개 모델을 평가합니다. MLflow에는 예측 시간별로 `two_target_mean`, `four_target_mean`, `six_target_mean` 아래에 구간별 모델 점수의 산술평균을 남깁니다. 120분 누적 이용량 MAE는 `rental_0_120`·`return_0_120`을 확인하세요.

#### 120분 학습과 재개 예시

서울에서 같은 피처 조합의 2024년 5월·6월을 120분으로 생성한 경우입니다. 학습·튜닝 CLI의 `--dataset-dir`에는 `features-*`의 바로 위 폴더를 지정합니다. 월별 생성·Prefect CLI에서는 학습셋 루트를 지정하면 시간별 하위 경로가 자동으로 붙습니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --dataset-dir data/training_sets/horizon-120m-v2 --profile features-base --train-months 2024-05 --validation-start 2024-06 --validation-end 2024-06 --max-minutes 120 --resume
```

#### 학습 화면 사용 순서

1. **학습셋 위치**와 **피처 조합**을 고릅니다. 팀원이 공유한 학습셋은 같은 Drive를 연결하고 **학습셋 새로고침**을 누르면 나타납니다.
2. 연도별로 학습 월을 고르고 검증 시작·종료 월을 지정합니다. 연도를 바꿔도 선택한 월은 유지됩니다. 학습 월은 검증 시작보다 앞서야 하고 검증 구간의 모든 월에 학습셋이 있어야 합니다.
3. **LightGBM**, **XGBoost**, **CatBoost**, **Random Forest** 중 하나를 고릅니다. **기본 설정**에서 적용값을 확인하거나 **사용자 정의**에서 손실함수와 알고리즘별 설정을 바꿉니다. 예를 들어 CatBoost의 Huber 손실을 고르면 경계값 `delta`가 나타납니다. 알고리즘을 오가도 같은 화면에서 입력한 값이 유지됩니다. **기본값으로 초기화**는 선택한 알고리즘에만 적용됩니다.
4. **검증 기준 → 모델 선택 지표**에서 MAE(기본값)·MSE·RMSE 중 하나를 고릅니다. 예를 들어 학습 손실함수를 Poisson으로 설정하고 검증 MSE로 모델을 비교할 수 있습니다.
5. **실행 요약 → 실행 제목**에 실험 이름을 입력합니다(선택, 최대 80자). 비워 두면 학습 시작일(KST, `YYYY-MM-DD`)을 사용합니다. 제목이 없는 이전 기록도 날짜로 표시합니다. 학습 CLI에서는 `--run-title "서울 1월 날씨 비교"`로 지정할 수 있습니다.
   제목 아래 **실행 설명**에 실험 목적이나 변경점을 여러 줄로 작성할 수 있습니다(선택, 최대 500자). CLI에서는 `--run-description "강수형태를 추가해 비 오는 날의 오차 비교"`로 지정합니다. **성능 검증 → 모델 목록**에서 모델을 선택하면 상세정보에 설명이 표시됩니다. 설명은 MLflow와 Drive 공유본에도 포함됩니다.
6. **실제 적용 설정**에서 파라미터를 확인하고 **학습 시작**을 누릅니다. **작업 진행**에서 구간별 모델의 학습과 검증·저장 결과를 확인할 수 있습니다. 제목은 모델 manifest와 MLflow에 저장되고 Drive에도 공유됩니다. **성능 검증**에서 같은 알고리즘의 제목이 겹치면 시각으로 구분합니다. 모델 상세의 **실행 ID와 저장 위치**에서 고유 ID와 경로를 확인할 수 있습니다.

대시보드 서버가 실행 중이면 브라우저를 새로고침하거나 닫았다가 다시 열어도 **학습 → 작업 진행**에서 현재 작업 또는 마지막 작업의 결과를 확인할 수 있습니다. 같은 대시보드 서버에 연결된 브라우저에서 같은 진행 상태를 표시합니다. 대시보드 서버를 재시작하면 진행 화면의 기록은 초기화됩니다.

`train_model_c.py`는 피처와 정답을 대여소·시각 키로 결합합니다. [학습 데이터 준비](src/ai_backend/training/model_c_preparation.py) 단계에서 학습과 검증을 분리하고, 각 기간 안에서 연속 선택한 월끼리만 정답을 이어 씁니다. 예를 들어 1월과 3월을 학습에 선택하면 1월 말 정답에 2월 거래를 사용하지 않습니다. 저장 모델의 재검증과 독립 테스트도 선택한 평가 기간이 끝나는 시각을 기준으로 같은 규칙을 적용합니다.

**기간 마지막 날의 구간별 정답 처리**

| 예측 시각(KST) | 0~30분 | 30~60분 | 60~120분 |
| --- | --- | --- | --- |
| 22:00 | 사용 | 사용 | 사용 |
| 22:10 | 사용 | 사용 | 제외 |
| 23:00 | 사용 | 사용 | 제외 |
| 23:20 | 사용 | 제외 | 제외 |
| 23:40 | 제외 | 제외 | 제외 |

각 구간은 끝 시각을 포함하지 않으므로 자정에 정확히 끝나면 사용할 수 있습니다. 기간을 넘는 정답은 임시 학습 파일에서만 `NULL`로 처리합니다. 관측된 0건은 유지하며, 모든 정답이 결측인 행만 제외합니다. 60분 누적 오차는 같은 방향의 두 구간 정답이 모두 있는 행으로 계산합니다. 표는 이용량 정답 기준이며 정각 재고 평가는 기간 안에서 시작·종료 재고를 모두 관측한 경우에만 가능합니다.

이 변경으로 평가 표본 수가 달라져 이용량 평가 버전을 `model-c-flow-v2`로 올렸습니다. 이전 결과와 비교하려면 저장 모델을 같은 기간으로 재검증하세요. 이전 방식으로 중단된 CatBoost 체크포인트는 재사용하지 않습니다. 평가 기준이 다른 기존 모델이 있는 워크플로우는 새로 시작하세요.

같은 실행에서 사용하는 모든 학습·검증 월의 `manifest.json`에 같은 `target_basis`가 있어야 합니다. 기준이 다르거나 확인할 수 없으면 해당 월을 표시하고 실행을 중단합니다. 결과 모델의 manifest에도 사용한 정답 기준을 저장합니다.

실행마다 `data/models/model_c/run-*/`에 모델 2·4·6개(LightGBM은 `.txt`, XGBoost는 `.ubj`, CatBoost는 `.cbm`, Random Forest는 `.skops`), 피처 순서와 범주 인코딩의 `manifest.json`, 월별·전체 대여·반납 지표의 `metrics.json`을 저장합니다. `--models-dir`로 저장 위치를 변경할 수 있습니다.

**성능 검증** 탭에서 설정 모델 폴더 또는 공유 Drive의 예측 시간별 모델 번들을 고릅니다. **일반 재검증**은 학습에 사용한 마지막 월 이후의 자료에서 실행할 수 있습니다. **독립 테스트**는 모델과 설정 선택에 사용한 마지막 검증 월까지 지난 자료에서만 실행합니다. 예를 들어 1~6월 학습, 7~8월 검증이면 8월은 재검증할 수 있고 독립 테스트는 9월부터 가능합니다.

### 대여·반납 지표와 평가 표본 읽기

**성능 검증 → 모델 비교**에서 비교 지표를 바꿔도 여섯 지표가 함께 표시됩니다. 학습 목적함수는 모델이 학습할 손실을 정합니다. 모델 선택과 Optuna 순위에는 MAE·MSE·RMSE 중 하나를 사용합니다. 화면의 비교 지표 변경은 저장된 선택 기준에 영향을 주지 않습니다.

| 지표 | 계산과 해석 |
| --- | --- |
| MAE·MSE·RMSE | 절대오차 평균(건), 제곱오차 평균(건²), MSE의 제곱근(건)입니다. 낮을수록 좋습니다. |
| WAPE | 절대오차 합을 실측 절댓값 합으로 나눈 백분율입니다. 낮을수록 좋으며 분모가 0이면 산출할 수 없습니다. |
| R² | 1에서 잔차제곱합을 실측 평균 기준 총제곱합으로 나눈 값을 뺍니다. 높을수록 좋습니다. 음수는 실측 평균으로 예측했을 때보다 제곱오차가 큼을 뜻합니다. 실측이 일정하거나 표본이 2개 미만이면 산출할 수 없습니다. |
| Bias | 예측에서 실측을 뺀 평균(건)입니다. 양수는 과대, 음수는 과소 예측입니다. 0에 가까워도 양쪽 오차가 상쇄됐을 수 있어 MAE와 함께 봅니다. |

음수 예측은 구간마다 0으로 보정합니다. 누적 대여·반납은 같은 행에서 해당 방향의 모든 구간에 정답이 있을 때 실측 합과 예측 합을 비교합니다. 여러 달은 유효 표본의 누적 통계로 계산합니다.

- **전체 타깃 평균**은 구간별 점수의 산술평균으로 순위에 사용합니다. RMSE는 타깃별 제곱근을 구한 뒤 평균냅니다. 한 타깃이라도 전체 기간에 유효 표본이 없으면 순위를 매기지 않습니다.
- **구간 전체 표본**은 구간별 행과 타깃의 쌍을 합쳐 계산합니다. 누적 구간과 재고는 제외합니다. 예를 들어 유효 표본이 100개인 타깃은 10개인 타깃보다 전체 MAE에 10배의 비중을 갖습니다.
- **대여·반납 후보**는 기간 경계를 적용한 후 구간 정답이 하나 이상 유효한 대여소·시각 행입니다. 각 구간의 확보율은 후보 중 해당 정답이 유효한 비율입니다. 구간 전체 후보는 후보 행 수에 구간별 타깃 수를 곱한 값입니다. 원본 수집률과 구분하세요. 같은 월·타깃에서 후보 수가 기록된 모델끼리 그 수가 다르면 개별 점수만 표시하고 순위와 개선율은 숨깁니다. 구버전의 미기록 값은 후보 수 대조에서만 제외합니다.
- **서울 실측 재고**는 60·120분별로 평가 기간 안에 종료 시점이 있는 정각 피처 행을 후보로 삼습니다. 시작과 종료 재고가 모두 관측된 행에서 평가하고, 과거 이용량까지 확보한 공통 표본으로 세 방법을 비교합니다. 미확정 후보의 확보율은 표시하지 않습니다. 대전과 30분 예측은 재고 평가를 지원하지 않습니다.
- **부분 평가**는 요청 월과 처리 월, 표본 부족 및 입력 오류를 먼저 확인하세요. 요청 기간이나 월별·전체 이용량 표본 수가 일치하지 않으면 종합 점수와 순위에서 제외합니다. 정답 기준이 섞이거나 불명확한 재검증에서는 구간 전체 표본 점수도 저장하지 않습니다. 구버전의 미기록 후보 수는 추정하지 않습니다. 미계산 지표는 기존 모델로 재검증해 새 평가 기록을 남길 수 있습니다. 이어 실행에서 신규 통계가 없는 월별 체크포인트는 해당 월을 다시 채점합니다. 기존 완료 모델과 평가 기록은 유지됩니다.

**모델 비교**는 지역, 예측 시간, 평가 구분과 기간, 월별 학습셋 조합과 버전, 정답·점수 계산 기준과 타깃별 표본이 일치하는 결과를 선택한 지표의 오름차순으로 비교합니다. 같은 월별 학습셋에서 직접 선택한 학습 피처나 알고리즘은 달라도 됩니다. 과거 실행은 보관된 지표를 조회할 수 있습니다. 새 실행의 `manifest.json`에는 선택한 지표와 사용한 데이터 버전이, `metrics.json`에는 타깃별 점수·평균·표본 수가 저장됩니다. MLflow에도 같은 지표와 점수가 기록됩니다. 일반 검증 지표는 `validation/`, 독립 테스트는 `test/` 아래에서 확인합니다. 학습 CLI와 Prefect CLI에서는 예를 들어 `--selection-metric mse`로 기준을 지정합니다.

재검증은 선택한 모델의 식별자와 일치하는 로컬 사본을 불러옵니다. 검증 월의 정답 기준은 피처·정답 Parquet과 함께 복사한 `manifest.json`에서 읽습니다.

공유할 모델은 네 정답별 모델 파일과 `manifest.json`을 함께 보관합니다. 기존 `.txt` LightGBM 실행을 읽을 수 있습니다. 외부에서 학습한 CatBoost `.cbm`과 XGBoost `.json`·`.ubj`도 같은 Model C 피처·정답 구조와 manifest를 갖추면 검증할 수 있습니다. CatBoost는 범주형 컬럼과 학습 시 사용한 `category_missing_token`이 필요하며, XGBoost는 범주형 컬럼과 `category_values`가 필요합니다. XGBoost 모델에 정수 범주의 자료형이 저장되어 있으면 재검증할 때 해당 자료형을 복원합니다. 저장된 `metrics.json`이 있으면 기존 지표도 표시합니다.

#### 실행자와 MLflow 학습 이력

`.env.example`의 `MODUTA_OPERATOR_ID`와 `MODUTA_OPERATOR_NAME` 항목을 각 PC의 `.env`에 채웁니다. 같은 팀원은 기기가 달라도 같은 ID를 사용합니다. `.env`를 불러오면 학습 버튼 옆에 실행자가 표시되고, 성능 검증 탭의 **실행자** 필터에서 해당 모델을 찾을 수 있습니다. 기존 모델이나 실행자 설정이 비어 있는 경우에는 **미기록**으로 표시합니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.ui.dashboard
```

- **로컬 MLflow**는 `data/mlflow/tracking.db`와 같은 폴더 아래의 아티팩트 폴더를 사용합니다. 위치는 `MODUTA_MLFLOW_DIR`로 지정할 수 있습니다. 학습과 재검증마다 실행자, 시작·종료 시각, 모델 설정, 검증 지표를 저장합니다. 월별 입력의 피처·정답 Parquet 내용을 SHA-256으로 식별해 MLflow의 데이터셋 입력과 manifest에 남깁니다. 검증 월에는 전체 피처와 정답을 로컬 임시 폴더로 복사해 체크섬과 지표 계산에 같은 파일을 사용합니다. 복사 중 원본 변경이 감지되면 다시 실행해야 합니다. 임시 사본은 실행 종료 시 정리됩니다.
- **모델 버전**은 모델 C의 구간별 파일을 묶는 모두타 `run_id`입니다. 로컬 `data/models/model_c/run-*/`의 기존 레이아웃에 `run.json`을 추가합니다. 공유 Drive가 연결돼 있으면 예측 시간별 공유 모델 경로에 MLflow 내보내기 형식의 `run.json`과 `artifacts/`를 게시합니다.
- **모델 목록**은 같은 실행의 Drive·로컬 사본을 한 번만 표시합니다. Drive 사본의 `metrics.json`을 읽을 수 없으면 같은 실행의 로컬 지표를 읽습니다. 실행 ID가 없는 외부 모델은 실행자, 생성 시각, 검증 월로도 실행을 구분합니다.
- **재검증 이력**은 모델 파일, 인코딩 설정, 실행 정보에서 계산한 식별자에 연결합니다. 공유 Drive의 `bike-ai/models/evaluations/<모델 식별자>/eval-*/`를 조회합니다. 이전 형식의 이력은 모델 목록에서 대상이 하나로 확인될 때 표시합니다. 이때 복사된 기록의 평가 ID가 다르면 모델 실행 ID가 일치하는 경우에만 개별 점수를 보여 주고 순위에서 제외합니다.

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

#### 모델별 순차 학습과 메모리

웹·CLI·Prefect의 최종 학습은 대여·반납 모델마다 새 프로세스를 하나씩 실행합니다. LightGBM·XGBoost·Random Forest 워커는 부모가 준비한 로컬 Parquet 경로와 범주 사전, 설정을 받아 해당 타깃에 유효한 행만 읽습니다. CatBoost는 기존 TSV와 전용 워커를 사용합니다. 모든 워커는 같은 PC의 실행 잠금을 공유합니다. 타깃마다 현재 설치된 코드를 새로 읽으므로 학습 도중에는 코드를 교체하지 마세요. 업데이트 후에는 실행 중이던 대시보드와 PC Worker를 재시작하세요.

워커가 종료되고 모델 저장과 완료 기록이 끝난 뒤 다음 타깃을 시작합니다. 이전 모델의 학습 행렬과 학습기 메모리가 다음 모델을 학습하는 동안 남지 않습니다. 프로세스 시작 비용이 있어 작은 데이터에서는 시간이 늘어날 수 있습니다. 한 모델을 학습할 수 있는 메모리는 여전히 필요합니다. 최종 학습 검증과 저장 모델 재평가는 한 달씩 처리합니다. 모델 하나를 열어 배치 예측값을 임시 디스크에 기록하고 해제한 뒤 다음 모델을 엽니다. 마지막에 같은 행의 예측을 결합합니다. 임시 디스크에는 월별 피처 사본과 모델별 예측값이 들어갑니다. 화면의 RSS는 부모와 자식 프로세스 메모리의 합계여서 공유 페이지가 중복될 수 있습니다. Optuna 탐색 후보는 기존 방식으로 학습하며 추천 설정의 최종 학습에 위 절차를 적용합니다.

#### 모델별 중간 저장

네 알고리즘 모두 대여·반납 모델 하나가 완성될 때마다 모델 폴더 아래 `.partial/<실행 ID>-<시도별 임의값>/bundle/`에 저장합니다. 시도 폴더의 `progress.json`에서 학습 조건과 타깃 순서, `completed`에 기록된 파일명·바이트 수·SHA-256을 확인할 수 있습니다. 예를 들어 3번째 모델 학습 중 종료되면 1·2번째 모델 파일과 완료 기록이 남습니다.

검증 후 모든 타깃의 파일 크기와 SHA-256을 다시 확인합니다. 확인을 통과하면 모델과 검증 결과를 기존 `run-*/` 폴더로 확정하고 해당 시도의 중간 기록을 정리합니다. 최종 `manifest.json`의 `models`는 기존 파일명 매핑을 유지하며 `model_sha256`에 타깃별 체크섬을 기록합니다.

실패한 시도는 모델 목록과 Drive 게시에서 제외합니다. 같은 실행 ID로 다시 시도해도 이전 파일은 남아 있으므로 디스크 여유 공간을 확인하세요. 일반 학습의 **이어서 학습** 또는 CLI의 `--resume`으로 네 알고리즘의 완료 모델을 복원할 수 있습니다. 같은 PC의 같은 모델 저장 위치에서 데이터 버전, 학습·검증 월, 예측 시간, 설정과 공유 제한 등이 일치하고 파일 크기와 SHA-256이 맞는 모델만 재사용합니다. 일치하는 모델이 없으면 처음부터 학습합니다. 중단된 모델은 첫 반복부터 시작하며 최종 `manifest.json`의 `resumed_targets`에 복원한 타깃을 기록합니다. CatBoost의 기존 자동 체크포인트도 유지합니다. Optuna 탐색 중인 후보는 중간 저장하지 않습니다.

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

**메모리와 중단 후 재개.** CatBoost는 타깃마다 별도 CPU 프로세스에서 학습하고 종료한 뒤 다음 타깃을 시작합니다. 한 타깃의 전체 학습 Pool은 여전히 메모리에 들어가야 합니다. 웹·CLI·Prefect에서 최종 모델 학습이 중단되면 같은 모델 저장 위치, 피처 조합, 학습·검증 월과 설정으로 다시 실행하세요. 월별 데이터를 다시 준비하고 체크섬을 확인한 뒤, 이미 완료한 타깃은 복원하고 중단된 타깃은 첫 반복부터 학습합니다. 완료된 모델 번들은 재개 후보에서 제외됩니다.

기본 모델 폴더의 `.catboost/<조건 해시>/`에 복구용 CBM을 임시 보관하고 최종 실행 저장 후 정리합니다. `.catboost/<run_id>.jsonl`에는 타깃별 입력 내보내기, Pool 생성, 학습 반복, 작업 종료 시점의 메모리 표본을 남깁니다. `parent_rss_bytes`와 `worker_rss_bytes`는 각 프로세스의 실제 메모리 사용량(RSS), `available_bytes`는 당시 시스템 가용 메모리입니다. 표본 사이의 순간 최대치는 더 클 수 있습니다. Optuna도 타깃별 프로세스를 사용하며 탐색 재개 단위는 기존의 Trial입니다.

최종 CatBoost 학습 중 부모 프로세스가 3초마다 메모리를 관측합니다. 로컬 JSONL의 `phase`는 마지막으로 시작한 단계, `elapsed_s`는 해당 타깃의 경과 초, `worker_peak_sample_bytes`는 관측한 자식 RSS 최댓값입니다. 작업 프로세스가 비정상 종료되면 종료 코드와 마지막 관측값을 남기고, 학습 화면과 MLflow 실패 요약에서 타깃·단계·로그 위치를 확인할 수 있습니다. PC나 부모 프로세스 전체가 종료된 경우에는 JSONL에 이미 기록된 표본까지 확인할 수 있습니다.

**임시 디스크 선택.** 각 PC의 `.env`에 `MODUTA_SCRATCH_DIR=D:/moduta-temp`처럼 로컬 SSD 폴더를 지정하고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 시작합니다. 기본값은 OS 임시 폴더입니다. 학습 탭에서 경로와 여유 공간을 확인할 수 있습니다. 월별 학습셋 생성·검증 복사본·DuckDB 작업 파일·LightGBM·Random Forest 메모리맵·CatBoost TSV가 해당 경로를 사용합니다. 검증 원본 복사와 메모리맵은 필요한 바이트를 미리 검사하고, 크기가 입력에 따라 달라지는 TSV는 최종 학습 JSONL에 생성 전후의 여유 바이트와 실제 파일 크기를 기록합니다. 정상 종료와 처리 가능한 예외 시 작업별 임시 폴더를 정리합니다. 결과 게시용 임시 파일은 원자적 이동을 위해 목적지 옆에 만듭니다.

**동시 실행.** 같은 PC·OS 계정에서는 데이터셋 생성, 학습, 튜닝, 재검증, 통합 워크플로우 중 하나를 실행할 수 있습니다. 다른 브라우저 창이나 CLI에서 동시에 요청하면 데이터 준비 전에 사용 중임을 알립니다. 워크플로우 안에서 시작한 생성·튜닝·학습은 같은 작업으로 이어집니다. Windows 잠금 위치는 `%LOCALAPPDATA%/MoDuTa/training-platform.lock`입니다. 실행이 끝나거나 프로세스가 종료되면 OS가 잠금을 해제하므로 파일을 수동으로 지울 필요가 없습니다.

#### Random Forest로 학습하기

**학습** 또는 **워크플로우** 탭에서 **Random Forest**를 고릅니다. CLI의 알고리즘 ID는 `random_forest`입니다. 다른 모델과 같은 월별 학습셋을 사용합니다. 비교할 때는 피처 조합, 학습·검증 월, 선택 지표를 맞춥니다.

다음 명령은 Drive 학습셋에서 대여·반납 모델 4개를 순서대로 학습하고 결과를 공유합니다. 로컬 학습셋을 사용할 때는 `--dataset-dir`을 생략합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm random_forest --dataset-dir "$drive\training_sets" --profile features-holidays-weather-precipitation-events-wx2 --train-months 2022-01 --validation-start 2022-02 --validation-end 2022-02 --drive-root "$drive"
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

[측정 스크립트](scripts/benchmark_random_forest.py)는 임시 폴더에서 학습·검증·저장 후 모델을 다시 불러옵니다. 기본값은 서울·Random Forest·60분입니다. `--algorithm`으로 lightgbm, xgboost, catboost, random_forest를 선택하고 `--region`과 `--max-minutes`로 지역과 예측 시간을 지정합니다. 복원 전후의 검증 월과 판본, 선택한 피처, 구간별·누적·통합 수요 지표와 후보·유효 표본 수, 재고 지표·확보 표본·실패 월·경고를 대조합니다. 정답 합이 0인 WAPE와 정답 분산이 0이거나 표본이 한 개인 R²는 양쪽에서 모두 미산출이면 일치로 봅니다. 두 번 모두 실측 자료가 없으면 재고 표본은 0입니다. 결과 JSON의 `inventory_notes`와 `local_only`를 확인합니다. 진행 상황은 표준 오류로 출력합니다. 측정용 모델과 MLflow 기록은 종료할 때 정리하며 Drive에 게시하지 않습니다.

```powershell
$env:MODUTA_DUCKDB_MEMORY_LIMIT = '1GB'
$profileId = 'features-holidays-weather-precipitation-events-wx2'
uv run --locked python scripts/benchmark_random_forest.py --profile $profileId --train-months 2022-01 --validation-month 2022-02
$months = 1..12 | ForEach-Object { '2022-{0:D2}' -f $_ }
uv run --locked python scripts/benchmark_random_forest.py --profile $profileId --train-months $months --validation-month 2023-01 --rounds 4
```

예를 들어 30분 월별 학습셋이 있는 폴더를 `--dataset-dir`로 지정하고 위 명령에 `--algorithm xgboost --max-minutes 30`을 추가하면 두 모델을 검사합니다. 서울 60·120분의 실측 재고와 과거 이용량 비교에는 `--inventory-dir`과 `--rental-dir`로 해당 정제 폴더를 지정하고 `overall`의 재고 표본 수와 `inventory_notes`를 확인합니다. 대전은 `--region daejeon`과 해당 지역의 기간·프로필을 사용합니다.

공통 학습셋 v2에서는 일반 학습과 같은 `--target-policy`와 `--training-features`를 사용합니다. 서울은 T01·T02, 대전은 A·B·C 중 해당 월에 준비된 정책을 지정합니다. 단일 정답 학습셋에서는 정책 옵션을 생략합니다. 피처 옵션을 생략하면 전체 열, 값 없이 지정하면 필수 열만 사용합니다. 다음 예시는 서울 30분 공통 프로필과 월별 파일이 있는 폴더를 사용합니다.

```powershell
uv run --locked python scripts/benchmark_random_forest.py --dataset-dir data/training_sets/horizon-30m --profile $commonProfileId --algorithm xgboost --max-minutes 30 --target-policy T01 --training-features month season weekend --train-months 2024-01 --validation-month 2024-02 --rounds 5
```

결과 JSON에서 `target_basis`, `target_policy`, `target_policy_version`, `training_features`, `feature_columns`, `validation_datasets`를 대조합니다. 대전 B와 C는 정답 파일이 같을 수 있습니다. `pooled_flows`는 모든 구간의 유효 표본을 합친 지표입니다. Optuna의 타깃별 동일 가중 평균과 구분합니다.

서울 60·120분 측정에서 `--inventory-dir`을 지정하면 검증에 필요한 재고 파일과 사용 가능한 대여 이력·수집 근거를 임시 폴더에 복사하고 체크섬을 확인합니다. 두 평가가 같은 사본을 사용하므로 사본을 저장할 디스크 공간이 필요합니다. 결과 JSON의 `inventory_inputs`에서 월별 입력 해시를 확인할 수 있습니다. `inventory_comparison`(60분)과 `inventory_comparison_120`(120분)에서는 모델 C·직전 재고 유지·과거 평균의 전체·월별·시간대별 점수, 개선율과 표본 확보율을 대조합니다. 표본 수는 정확히 일치해야 합니다.

`stage_seconds`는 진행 이벤트 사이의 경과 시간(초)입니다. 재고 입력 사본을 만들 때는 해당 비용(`inventory_snapshot`)을 따로 표시하며 학습·검증·저장 시간에 포함합니다. 초기화와 검증 사본 준비(prepare), 월별 결합·인코딩(data), 워커 실행과 타깃 저장(fit), 검증·진단(score), 결과 저장(save), 모델 복원·재검증(reload)을 포함합니다. 순수 추론 시간은 별도로 측정합니다. [전후 측정과 실제 실험 계획](docs/model-c-optimization.md)에서 비교 조건과 표본 기준을 확인하세요.

측정 JSON에서 `sampled_peak_rss_bytes`는 부모, `sampled_worker_peak_rss_bytes`는 하위 프로세스 전체, `sampled_combined_peak_rss_bytes`는 같은 시점의 부모와 하위 프로세스 RSS 합계 중 단계별 최댓값입니다. 여러 프로세스가 공유하는 메모리는 중복 집계될 수 있습니다. Windows의 `windows_peak_working_set_bytes`는 부모만 포함합니다.

아래는 타깃별 프로세스 분리 전에 서울 로컬 학습셋의 피처 14개로 측정한 예입니다. Windows RAM 16GB, Python 3.13, scikit-learn 1.9.1, DuckDB 제한 1GB에서 실행했습니다. 학습 시간에는 데이터 준비, 검증과 모델 저장이 포함됩니다.

| 학습 → 검증 | 모델당 트리 | 모델당 학습 행(앞 30분 / 뒤 30분) | 프로세스 최대 작업 집합 | 학습 / 재검증 | 모델 4개 합계 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022년 1월 → 2월 | 100 | 355,776 / 355,774 | 556.4 MiB | 41.86초 / 8.11초 | 50.5 MiB |
| 2022년 전체 → 2023년 1월 | 4 | 15,197,305 / 15,197,371 | 1.89 GiB | 129.25초 / 3.61초 | 9.7 MiB |

연간 실험은 입력 규모를 확인하려고 트리 수를 줄였습니다. 1년 전체에 기본 트리 100개를 적용하거나 여러 해를 합친 경우의 최대 메모리는 측정하지 않았습니다. 단계별 RSS는 0.1초 간격의 관측값이고 표의 최대 작업 집합은 Windows가 기록한 프로세스 전체 최댓값입니다.

임시 디스크에는 타깃 하나당 `유효 학습 행 수 × (4 × 피처 수 + 8)`바이트의 메모리맵을 만듭니다. 연간 예시에서 약 928 MiB입니다. 월별 중간 파일, 검증 사본, DuckDB 임시 파일, 모델을 위한 공간도 따로 확보하세요.

### 서울 Q04 공통 평가

**성능 검증 → 서울 Q04 · 공통 평가**에서 Drive 표시가 있는 `seoul-q04-dc34e00ab14e94b72dd1`을 선택합니다. 팀원이 같은 평가셋을 다시 만들 필요는 없습니다. **평가셋·기록 새로고침**으로 목록을 갱신합니다. 첫 재채점 때 평가 키를 로컬에 복사하고 월별 SHA-256을 대조합니다.

재채점 시 로컬 평가 키나 명세가 누락되거나 손상됐으면 같은 ID의 Drive 사본을 검증한 뒤 자동 복구합니다. 로컬 `scores/`의 기존 기록은 유지합니다. Drive 사본도 검증에 실패하면 로컬 파일을 보존하고 재채점을 중단합니다.

새 표본이 필요할 때만 **Q04 평가셋 생성**을 누릅니다. 웹은 2025년 7~12월의 대여소·시각과 실측 정답을 고정해 자동 공유합니다. 생성에는 공유 Drive의 대여소 기준판, 2025년 전체 10분 거래 실적, 하반기 정각 재고가 필요합니다. 1~6월 거래를 기준으로 대여소 이용량 그룹을 정합니다. 아래 CLI는 로컬에만 생성합니다. 이후 웹에서 **평가셋을 Drive에 공유**할 수 있습니다.

```powershell
$drive = Read-Host '이 PC에서 열 수 있는 공유 Drive의 bike-ai 폴더 경로'
uv run --locked python -m ai_backend.training.q04 "$drive"
```

**Q04 피처 위치** 한 곳에 각 모델의 7~12월 학습셋을 준비합니다. 각 월 폴더에 `features.parquet`과 `targets.parquet`이 모두 있어야 목록에 표시됩니다. 공유 Drive에서는 월이 일치하는 `manifest.json`도 필요하며, 명세에 `quality_file`이 지정돼 있으면 `quality.json`도 있어야 합니다.

평가 시작 전에 학습한 서울 120분 모델을 함께 선택하고 **Q04 재채점**을 누릅니다. 채점에는 Q04에 고정된 10분 거래 기록과 정각 재고 실측을 씁니다. 예측을 빠뜨린 모델이 있으면 예측률과 공통 표본 수를 함께 확인하세요.

평가셋과 결과는 로컬 `data/evaluation/<평가셋 ID>/`에 보관합니다. 공유 경로는 `bike-ai/evaluation/seoul/<평가셋 ID>/`입니다. 웹은 공유 가능한 결과만 `scores/<실행 ID>.json`에 자동 게시합니다. 화면의 실행 ID가 `q04-0123456789ab`이면 파일명은 `q04-0123456789ab.json`입니다. 같은 ID의 다른 파일은 덮어쓰지 않습니다. 연결이 끊기면 로컬 결과를 유지하므로 복구 후 **결과를 Drive에 공유**를 누르세요. [검사 결과 및 화면 사용법](docs/seoul/06-evaluation.md)

### 저장 모델의 결과를 보고 다시 실험하기

1. **성능 검증 → 모델 상세정보**에서 **학습·검증 오차와 피처 중요도**를 엽니다. 새 학습의 각 구간·방향별로 고정 표본의 MAE 곡선과 중요도 상위 20개, 다음 실험 제안을 확인합니다. 표본은 학습·검증 각각 최대 4,096행, 곡선은 실제 트리 수 기준 최대 10개 지점입니다. 모델 선택 점수는 전체 유효 검증 자료를 사용합니다.
2. **저장된 학습 설정 → 이 모델 설정으로 새 학습**을 누릅니다. 학습 탭에서 복사된 알고리즘과 사용자 정의 값을 편집합니다. 기간·피처 조합·최대 예측 시간·선택 지표는 직접 확인합니다. 새로고침하면 원본 설정을 다시 불러와야 합니다. 학습 시작 전까지 새 실행이나 모델 파일이 만들어지지 않습니다.
3. **모델 비교**에서 두 개 이상의 기록을 고르면 **모델별 파라미터 비교**에서 다른 값을 확인할 수 있습니다. **시간대·대여소 규모별 재고 오차**는 정각 재고와 비교한 60분·120분 결과입니다. `rack_count`가 없으면 규모는 미확인으로 표시합니다.

이전 보고서에는 일부 항목이 없을 수 있습니다. 새 학습은 `metrics.json`에 `training_diagnostics`를, 재고 평가를 포함한 학습·재검증은 `inventory_breakdown`을 기록합니다. [실습 화면](docs/seoul/05-training.md)과 [다음 실험 선택](docs/seoul/07-tuning.md)을 참고하세요.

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

학습 탭, Prefect 워크플로우와 CLI는 [공통 튜닝 모듈](src/ai_backend/training/tuning_context.py)에서 실행 지역에 맞는 학습셋과 Study를 확인합니다. 서울은 기존 경로와 명령을 그대로 씁니다. 대전은 2025년 6월까지 학습하고 2025년 7~12월 중 연속된 기간으로 후보를 비교합니다. 2026년 상반기는 독립 테스트용입니다.

대전 예시에서는 내부 ID v1과 정답 정책 A를 적용해 2025년 6·7월 기본 조합을 미리 만듭니다. 이때 프로필은 `features-base-id_v1`입니다. 내부 ID가 없는 기존 A 기본 조합은 `features-base`입니다. 다른 정책이나 피처 조합을 사용한다면 `--profile`에 학습 월과 검증 월이 함께 들어 있는 실제 학습셋 폴더명을 지정하세요. 새 탐색, 재개와 조회 모두 `--region daejeon`을 지정합니다. 아래 재개 명령은 첫 실행이 중단돼 남은 Trial이 있을 때 사용합니다.

```powershell
uv run --locked python -m ai_backend.training.tune_model_c --region daejeon --study-name tashu-demo --profile features-base-id_v1 --train-months 2025-06 --validation-start 2025-07 --validation-end 2025-07 --trials 2
uv run --locked python -m ai_backend.training.tune_model_c --region daejeon --resume tashu-demo
uv run --locked python -m ai_backend.training.tune_model_c --region daejeon --show-study tashu-demo --share-drive "$drive"
```

학습 탭에서 실행한 대전 Study는 `data/optuna/regions/daejeon/`에 저장합니다. 워크플로우에서 실행한 탐색은 해당 작업 폴더 아래에 보관하며 실패 시 같은 워크플로우에서 재개합니다. 완료된 대전 Study의 공유본은 `regions/daejeon/tuning_studies/`에 저장합니다. **성능 검증**에서 공유 모델의 원본 Study와 선택한 Trial을 다시 확인할 수 있습니다.


**학습 → 모델 설정 → Optuna 자동 튜닝**에서 알고리즘, 손실함수 후보, 파라미터별 탐색 범위와 Trial 수를 정합니다. **검증 기준**에서 MAE·MSE·RMSE 중 하나를 고르면 **실행 요약**에 탐색 설정과 예상 학습 횟수가 표시됩니다. **튜닝 시작**을 누르면 선택한 학습·검증 월로 로컬 Prefect 탐색을 시작합니다.

실행 화면에서 처리한 Trial 수, 남은 수, 현재 최고 점수, Trial별 점수와 누적 최저 점수를 확인할 수 있습니다. **추천 TOP 5**에서 Trial을 선택하면 해당 설정과 타깃별 검증 지표가 표시됩니다. **추천 설정 복사**는 선택한 Trial의 지역, 학습 설정과 튜닝 검증 월을 JSON으로 복사합니다. 지역이 없는 기존 추천 설정은 서울로 간주합니다. 파일로 저장해 같은 알고리즘의 학습 CLI에 `--settings`로 전달하면 해당 월이 모델에 기록되고, 독립 테스트는 모델 선택에 사용한 마지막 월 이후부터 가능합니다. 기존 하이퍼파라미터 전용 JSON도 사용할 수 있습니다. **학습 설정으로 불러오기**는 같은 값을 사용자 정의 폼에 채우고 해당 검증 지표를 선택합니다. 학습·검증 월은 화면에 선택한 기간을 유지합니다. 내용을 확인하고 **학습 시작**을 누르면 최대 예측 시간에 맞춰 최종 모델 2·4·6개를 학습합니다.

페이지를 다시 열었을 때는 **튜닝 이력 → 저장된 Study → 결과 열기**로 진행 상황이나 완료 결과를 조회합니다. 남은 Trial이 있는 로컬 Study는 **이어 실행**을 누르면 저장된 데이터 버전·기간·탐색 설정·시간 제한으로 남은 횟수만 실행합니다. 예를 들어 목표 20개 중 5개를 마쳤다면 같은 Study에 15개를 이어 기록합니다. **튜닝 시작**은 새 Study를 생성합니다. 기본 폴더는 `data/optuna`입니다. CLI에서 다른 저장 폴더를 사용했다면 대시보드 실행 시 `--tuning-dir <폴더>`를 지정합니다.

기존 월별 학습셋에서 알고리즘 하나를 선택하고 모든 대여·반납 모델에 함께 적용할 설정을 찾습니다. 학습·검증 월을 한 번 준비해 모든 Trial이 동일한 피처, 정답, 범주 사전을 사용합니다. 3 Trial의 탐색 비용은 60분 기준 최대 12회, 120분 기준 최대 18회입니다. 추천 설정으로 최종 번들을 만들 때 각각 4회, 6회를 별도로 학습합니다.

아래는 로컬 학습셋에 `features-base`의 2024년 1~3월이 있을 때 1~2월로 학습하고 3월 MSE로 순위를 매기는 PowerShell 예시입니다. `--dataset-dir`에는 공유 Drive의 `training_sets` 경로도 지정할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.training.tune_model_c `
  --dataset-dir data/training_sets --profile features-base `
  --train-months 2024-01 2024-02 --validation-start 2024-03 --validation-end 2024-03 `
  --study-name seoul-mse --algorithm lightgbm --selection-metric mse --trials 3 --seed 42 |
  Set-Content -Encoding utf8 -LiteralPath data/tuning-result.json
```

진행 상황은 터미널의 표준 오류에, 완료 결과는 표준 출력의 JSON에 나옵니다. `ranking`은 선택 지표에 따라 전체 타깃 점수의 평균이 작은 순서입니다. `trials`에는 Trial 번호, 상태, 실제 적용 설정, 월별·전체 지표, 표본 수와 실패 사유가 기록됩니다. 학습·검증에 사용한 월별 데이터의 SHA-256도 함께 저장됩니다. Prefect가 탐색을 실행하며, 각 Trial은 완료되는 즉시 이 PC의 `data/optuna/<Study 이름>/study.sqlite3`에 저장됩니다. `--storage-dir`로 로컬 저장 폴더를 바꿀 수 있습니다.

`--algorithm`은 `lightgbm`, `xgboost`, `catboost`, `random_forest`를 지원합니다. 기본 Sampler는 TPE이고 `--sampler random`으로 바꿀 수 있습니다. `--timeout-seconds`는 Optuna 탐색 시간에 적용됩니다. 이미 시작한 Trial은 해당 타깃을 모두 평가하므로 종료 시각이 제한 시간을 넘을 수 있습니다. 최종 테스트 월은 **성능 검증 → 독립 테스트**에서 사용합니다.

같은 Study를 다른 터미널에서 조회하거나 중단 후 이어서 실행할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.training.tune_model_c --show-study seoul-mse
uv run --locked python -m ai_backend.training.tune_model_c --resume seoul-mse --trials 5
```

위 예시에서 3개가 이미 끝났다면 2개를 추가로 실행합니다. `--trials`를 생략하면 기존 목표를 채웁니다. `--timeout-seconds`를 생략하면 마지막으로 저장한 시간 제한을 이번 탐색에 다시 적용합니다. 예를 들어 60초로 시작하면 재개한 탐색에도 60초가 주어집니다. 재개할 때 120초를 지정하면 이후 재개에도 120초가 적용됩니다. 저장된 제한이 없으면 시간 제한 없이 진행합니다. 별도 학습셋 폴더나 Study 저장 폴더를 사용했다면 재개할 때도 `--dataset-dir`, `--storage-dir`를 지정합니다. 조회 결과의 `status`, `trial_counts`, `remaining_trials`로 진행 상황을 확인합니다. 시간 제한으로 일부만 끝난 상태는 `PARTIAL`입니다. 강제 종료로 실행 중이던 Trial은 다음 재개에서 중단으로 기록하고 남은 목표를 채웁니다. 평가에 실패한 후보는 시도 횟수에 포함합니다.

재개 시 학습·검증 데이터의 체크섬, 기간, 알고리즘, 탐색 범위와 평가 지표를 대조합니다. 조건이 바뀌면 새 Study 이름으로 시작합니다. 한 Study에는 한 번에 한 실행이 기록합니다. SQLite는 각 PC의 로컬 디스크에 두고, 학습셋은 기존 Drive 경로에서도 읽을 수 있습니다.

MLflow의 `moduta-model-c` 실험에서 Study는 부모 실행, 각 Trial은 자식 실행으로 표시됩니다. Trial별 적용 설정, 타깃별 검증 점수와 표본 수를 확인할 수 있습니다. 같은 Study를 재개하면 같은 부모 아래 이력을 이어 기록합니다. 저장 위치는 `MODUTA_MLFLOW_DIR` 또는 `--tracking-dir`로 지정하며, `--no-mlflow`로 로컬 Study만 기록할 수도 있습니다.

월별 통합 명령 `python -m ai_backend.flows.training_pipeline`에는 `--tune-trials 3`을 추가합니다. 월별 학습셋 품질 확인·공유가 끝나면 해당 버전으로 튜닝하고, 1위 Trial의 설정으로 구간별 모델을 다시 학습하여 검증·게시합니다. 사용자 탐색 범위는 `--tune-space <JSON 파일>`로 전달합니다. 이 경로의 Study는 해당 워크플로우 폴더의 `studies/` 아래에 저장하며, 기존 `--resume <워크플로우 ID>`로 재개합니다. 일반 학습은 기존 옵션으로 실행합니다.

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
2. 학습 시작·종료 월과 검증 시작·종료 월을 고릅니다. 예를 들어 학습을 2024-01~2024-12, 검증을 2025-07~2025-12로 선택하면 두 기간 사이의 6개월은 건너뜁니다. 한 달만 쓰려면 시작과 종료를 같게 선택합니다.
3. 예측 시간과 정답 정책을 정하고 **공통 피처 확인**을 누릅니다. 양쪽 기간의 모든 월에 적용할 피처를 고릅니다. 필수 입력이 누락되면 해당 월을 확인하고, 선택 피처의 누락 월은 **선택 불가**에서 봅니다. 자동 정제 표시는 원본이 있는 경우이며 실제 생성 단계에서 다시 검사합니다.
4. 알고리즘을 고르고 **워크플로우 실행**을 누릅니다. **Optuna 탐색 후 추천 설정으로 학습**을 켜면 지정한 횟수(기본 5 Trial)만큼 탐색하고 추천 설정으로 구간별 모델을 다시 학습합니다.
5. **실행 기록**에서 월별 정제·학습셋 생성·품질 확인과 학습·검증의 상태, 소요 시간, 오류 및 Prefect 실행 ID를 봅니다.

학습셋만 필요하면 **데이터 목록·생성 → 기간 선택**에서 같은 방법으로 정제된 입력을 확인하고 **선택 기간 데이터셋 생성**을 누릅니다. 한 구간만 생성할 때는 **검증 기간도 함께 생성**을 끕니다. 기존 월은 입력과 품질을 검증해 재사용하고 실패한 달에서 중단합니다. 문제를 해결한 뒤 같은 범위와 피처로 다시 실행합니다. 한 달 생성과 마찬가지로 서울은 Drive 공유까지 진행하고 대전은 로컬에 저장합니다.

**누락된 10분 집계와 선택한 S-DoT 정제**는 해당 월 결과가 비어 있을 때 Drive 원본으로 생성합니다. 대여·반납은 연도 폴더의 월별 CSV 또는 ZIP으로 처리하며, 직전 달 원본이 있으면 다음 달로 넘어간 반납을 포함합니다. S-DoT는 위치 기준판과 주간 관측을 사용합니다. 대여소 기준판, 선택한 날씨·교통·행사 등은 기존 경로에서 읽습니다. 실측 재고는 준비된 파일을 사용하며 관측이 있는 경우 기준 모델 지표를 계산합니다.

**안전 정지 및 이어 실행**

1. **워크플로우 → 실행 기록**에서 해당 ID를 선택하고 **작업 중지 예약**을 누릅니다. **중지 예약 중**에는 단계 목록에서 현재 월·모델·Trial과 진행 메시지를 확인합니다. 현재 작업에 시간이 걸릴 수 있습니다. 마지막 게시까지 이미 마쳤으면 완료로 남습니다.
2. 서버가 작업을 마쳐 **정지 완료**가 되면 같은 기록의 **이어 실행**을 누릅니다. 실패한 경우에는 표시된 원인을 먼저 해결합니다. CLI에서도 기존 `--resume <워크플로우 ID>`를 사용합니다. 입력과 설정을 바꾸려면 새 실행을 만듭니다.
3. 브라우저를 닫아도 서버 작업은 계속됩니다. 재접속하면 실행 기록과 서버의 파일 잠금을 확인합니다. 강제 종료 후 잠금이 풀린 기록은 **실행 중단**으로 표시됩니다. 마지막 저장 이후의 계산은 반복될 수 있습니다. 이 제어는 해당 PC의 통합 워크플로우에서만 제공합니다. 일반 학습·독립 검증·원격 Worker 요청에는 적용하지 않습니다.

중지 예약이 접수되거나 정지가 완료된 뒤 실행 기록을 읽지 못하면 **1회차 정지 완료 · 최신 상태 확인 불가**처럼 마지막으로 확인한 회차와 결과를 표시합니다. 같은 화면에서 **이어 실행**을 누르면 새 회차가 확인될 때까지 이전 회차의 정지 안내를 숨깁니다. 조회 오류가 발생하면 **실행 기록 새로고침**으로 현재 상태를 확인하세요.

대전 120분 정책 A의 학습셋을 복구할 때는 원래 사용한 사전 생성 정답 또는 증강 정답을 유지합니다. 새 월을 생성할 때는 사용 가능한 자료에 따라 자동으로 선택합니다. 정답 명세에 이후 월이 추가되어도 기존 월에 적용되는 범위와 실제 입력이 그대로인 경우에만 복구합니다.

| 처리 단위 | 정지 시점과 복구 기준 |
| --- | --- |
| 월별 정제·생성·품질·공유 | 각 단계가 끝난 뒤 정지합니다. 정상 월은 입력과 품질을 다시 확인합니다. 최종 모델 저장 전 이 실행이 만든 월의 원래 manifest가 일치하면 손상된 파일을 임시로 재생성해 동일 데이터 ID를 확인한 뒤 교체합니다. 출처가 불명확하거나 원본이 바뀌면 중단합니다. |
| Optuna | 현재 Trial을 기록하고 멈춥니다. 같은 Study의 남은 횟수만 실행합니다. 진행 중 강제 종료된 Trial은 기존 복구 규칙을 따릅니다. |
| 모델 C | LightGBM·XGBoost·CatBoost·Random Forest 모두 회귀 모델 하나를 저장한 뒤 멈춥니다. 30·60·120분 구성은 각각 2·4·6개입니다. 학습 조건과 데이터 버전, 파일 체크섬이 맞는 완료 모델을 복원합니다. CatBoost의 기존 복구 파일도 사용합니다. 복원할 수 없는 모델은 처음부터 학습합니다. |
| 월별 검증 | 대여·반납과 지원 구간의 재고 평가가 끝난 월부터 저장합니다. 실측이 없으면 관측 표본이 없는 결과로 남습니다. 재고 계산이나 자료 읽기에 실패하면 정상 완료로 게시하지 않습니다. 일부 완료 월은 재개할 때 월 단위로 다시 계산합니다. |

기본 경로는 `data/workflows/<ID>/workflow.json`, 같은 폴더의 `studies/`와 `validation/YYYY-MM.json`, 모델 출력 폴더의 `.partial/`입니다. 월별 검증 파일에는 모델 해시, 데이터 버전, 평가 기간·구간, 재고·과거 이용량의 입력 해시와 누적 통계를 저장합니다. 전체 RMSE는 제곱 오차 합을 전체 표본 수로 나눈 뒤 제곱근을 구합니다. 재고 확보율과 시간대별 기준 모델 비교도 같은 표본의 통계를 합칩니다. 입력 또는 평가 버전이 다르거나 파일 검증에 실패하면 해당 통계를 사용하지 않습니다.

검증 통계는 임시 파일을 확인한 뒤 교체합니다. 재고 입력의 체크섬을 계산하기 전에 새로 확인한 파일 목록을 기록합니다. 계산을 마친 뒤에는 입력 해시를 `YYYY-MM.partial.json`에 기록하고 해당 월 저장이 성공하면 지웁니다. 부분 기록은 입력 유실 확인에만 사용합니다. 같은 실행에서 여러 월이 참조하는 재고·과거 이용량·수집 근거 파일의 버전을 대조하며, 전체 결과를 확정하기 전에 입력을 다시 확인합니다. 변경이 감지되면 검증을 중단합니다. 파일 상태가 안정된 뒤 이어 실행하면 입력이 달라진 월을 다시 계산합니다. 실제 원본이나 전체 예측 결과는 검증 체크포인트에 복제하지 않습니다.

월별 검증을 시작할 때 해당 월과 월말 평가에 필요한 다음 달의 재고, 직전 56일의 이용량, 적용할 수집 근거 파일 목록을 확정합니다. 처음부터 없는 선택 자료는 제외합니다. 같은 실행에서 사용한 파일이 사라지면 검증을 보류하므로 Drive 연결과 파일 동기화를 확인한 뒤 **이어 실행**을 누르세요. 내용이 변경된 입력은 해당 월을 다시 계산합니다. 재고 입력이 있는 이전 v2·v3 기록은 한 번 다시 계산해 v4로 저장합니다. 검증할 월의 재고·과거 이용량·수집 근거는 임시 폴더에 복사하고 SHA-256을 확인한 사본으로 계산합니다. 임시 디스크에 해당 월의 입력을 담을 공간이 필요합니다. 재고 검증 기록이 손상되면 원본 기록을 보존하고 재개를 차단합니다. 정상 기록을 복원하거나 입력을 확인한 뒤 새 실행을 만드세요.

**로컬 저장과 복구 파일 정리** — 이어 실행에서 모델 파일, `manifest.json`, `metrics.json`을 확인하고 최종 로컬 폴더로 게시한 뒤에만 이전 복구 파일을 정리합니다. `.partial/`에서는 실행 ID·학습 조건과 소유권이 확인된 이전 시도만, `validation/`에서는 해당 실행의 검증 대상 월에 속한 정상·부분 기록만 정리합니다. 다른 실행, 링크·Junction, 소유권이 불명확한 경로는 남깁니다. 정리 오류는 경고로 기록합니다. Drive 게시가 실패하면 완성된 로컬 모델과 지표로 게시를 재시도합니다.

안전 정지 시 Prefect UI에서 개별 Task가 실패로 보일 수 있습니다. 대시보드의 **정지 완료** 또는 `workflow.json`의 `stopped`를 확인한 뒤 같은 실행을 이어가세요. Windows 파일 잠금으로 인한 일시적인 접근 거부는 실행 기록 읽기와 실행 기록·검증 파일 교체 시 0.05초 간격으로 최대 5회 시도합니다. 임시 파일 생성과 쓰기는 재시도하지 않습니다. 실행 중이거나 중지 예약 중인 작업의 활성 여부를 확인하려면 워크플로우 폴더에 잠금 파일을 만들고 열 수 있는 쓰기 권한이 필요합니다.

**버전 전환 및 롤백** — 안전 정지된 워크플로우는 안전 정지 및 이어 실행 기능을 지원하는 플랫폼 버전에서 재개해야 합니다. 구버전으로 롤백해야 하는 경우 기존 실행 기록(`data/workflows/<ID>/`)과 체크포인트(`studies/`, `validation/`, 모델 폴더의 `.partial/`)를 삭제하거나 변경하지 말고 보존한 뒤 호환 가능한 버전에서 다시 실행하세요.

**모델 C 평가 후 게시 전 롤백** — 서울·대전 모두 가능하면 현재 버전에서 Drive 게시까지 마친 뒤 롤백하세요. WAPE·R²와 구간 전체 표본(`pooled_flows`)을 저장한 실행은 구버전이 `metrics.json`과 MLflow 기록을 대조하지 못해 게시 전에 멈출 수 있습니다. 이 경우 지표를 삭제하거나 변환하지 말고 로컬 모델, 실행 기록과 MLflow 내보내기를 그대로 보존하세요. 새 지표를 지원하는 버전으로 돌아와 같은 PC에서 같은 지역과 워크플로우 ID로 **이어 실행**하세요. 저장된 모델과 입력 판본이 일치하면 재학습 없이 게시 검증을 다시 진행합니다.

워크플로우 요청과 실행 기록은 각 PC의 `data/workflows/`에 저장합니다. 화면을 다시 열고 실패한 기록을 선택해 **이어 실행**을 누를 수 있습니다. 입력 체크섬과 품질 기록이 일치하는 학습셋, 같은 요청에서 완성된 모델은 재사용합니다. 월별 **학습셋 공유**는 품질 확인 직후 실행합니다. 학습 단계는 월별 학습셋을 한 번의 실행으로 학습하고 검증 점수를 계산합니다. 마지막 단계는 저장된 모든 모델, 검증 지표와 MLflow 완료 기록을 확인해 Drive에 게시합니다. 게시에서 실패했다면 완료된 모델로 이어서 게시합니다. 정제·월별 생성·품질 확인·게시에서 일시적인 파일 I/O 오류는 Prefect가 한 번 다시 시도합니다.

Prefect API가 설정돼 있으면 해당 서버에 실행을 기록합니다. API URL이 비어 있거나 설정된 로컬 포트에 서버가 꺼져 있으면 작업용 로컬 Prefect 서버를 자동으로 기동합니다. 고정 주소에서 Prefect 화면을 사용하려면 별도 터미널에서 `uv run --locked prefect server start`로 실행할 수 있습니다. [로컬 Prefect 서버 안내](https://docs.prefect.io/v3/how-to-guides/self-hosted/server-cli)

```powershell
uv run --locked python -m ai_backend.flows.training_pipeline --drive-root "$drive" --train-months 2024-01 2024-02 --validation-start 2024-03 --validation-end 2024-03
uv run --locked python -m ai_backend.flows.training_pipeline --resume "<워크플로우 ID>"
```

60분 요청은 구버전에서도 읽을 수 있도록 `workflow.json`의 요청에서 `max_minutes`를 생략합니다. 30분·120분 요청은 예측 시간을 명시합니다.

평가 기준 v1에서 60분 모델 학습을 마치고 게시 전에 중단했다면 원래 워크플로우 ID로 재개하세요. 학습 완료 기록과 모델 ID, 설정, 데이터 버전, 검증 지표와 MLflow 기록을 대조한 뒤 원래 v1 결과를 게시합니다. v2와 비교할 지표가 필요하면 새 워크플로우로 실행하세요.

기상·강수형태·기압 보완 정책이 바뀌기 전에 저장한 평가 기준 v2 모델은 마지막 진행 기록이 실패한 경우에도 같은 ID로 게시를 재시도할 수 있습니다. 기존 월별 품질 기록과 저장 모델 검증이 모두 통과해야 학습 상태가 재사용으로 바뀝니다.

**추정 0건 v1**은 위 평가 기준과 별개인 정답 생성 방식입니다. 이 방식으로 학습한 모델은 게시 재시도를 지원하지 않습니다. 추정 0건 v2 학습셋을 생성하고 새 워크플로우로 학습하세요.

CLI에서 누락 정제를 실행하려면 `--prepare-missing`을 추가합니다. 웹과 CLI 모두 `--workflow-dir`로 실행 기록 폴더를 지정할 수 있습니다.

워크플로우 CLI(`python -m ai_backend.flows.training_pipeline`)의 종료 코드는 다음과 같습니다.

- `0`: 정상 완료
- `1`: 실행 실패
- `2`: 명령어 인자 오류(`argparse`)
- `3`: 안전 정지 완료(표준 출력에 `안전 정지 완료` 출력)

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

### 데이터 정제 스크립트

아래 입출력 경로는 공유 Google Drive의 `bike-ai/`를 기준으로 합니다. 각 스크립트는 프로젝트 루트에서 `uv run python -m ai_backend.preprocessing.<모듈명> --help`로 실행 옵션을 확인할 수 있습니다. 로컬 처리에는 Git에서 제외되는 `data/`를 사용할 수 있습니다.

#### 중단된 정제 게시 복구

여러 파일을 함께 게시하다 멈추면 **처음과 같은 파일 목록으로 정제를 재실행**할 수 있습니다. 정제 원본 없이 교체 전 결과만 복원하려면 아래 절차를 사용합니다. 복구하면 중단된 게시에서 새로 만든 파일과 남은 교체 대기본이 제거됩니다. 이미 완료한 게시에는 적용되지 않습니다.

1. 다른 PC에서도 해당 출력 폴더에 쓰는 정제 작업을 멈추고 Drive 동기화가 끝났는지 확인합니다. `$output`은 `.publication-pending`이 들어 있는 출력 폴더입니다. 아래 명령으로 복구 범위를 먼저 확인합니다.

   ```powershell
   $output = Join-Path $drive 'processed\bike\seoul\rental_10min'
   uv run --locked python -m ai_backend.preprocessing.publication --inspect "$output"
   ```

2. 출력 경로와 복원·제거할 월별 파일이 의도한 작업에 해당하는지 확인합니다. 복구할 기록이 없으면 여기서 마칩니다. 게시 기록 없이 임시 폴더만 남았다면 정리해도 되는지 확인합니다. 목록 확인만으로 백업 검사가 완료되지는 않습니다.
3. **같은 PC와 경로에서** 마지막 줄의 `--expect` 뒤에 표시된 64자리 확인값만 입력합니다. 이전의 `--recover` 단독 명령은 더 이상 실행되지 않습니다.

   ```powershell
   $expected = Read-Host '확인한 게시의 64자리 확인값'
   uv run --locked python -m ai_backend.preprocessing.publication --recover "$output" --expect "$expected"
   ```

4. 복구 명령은 게시 잠금을 잡고 경로·임시 폴더와 기록 파일의 식별 정보·기록 내용을 다시 대조합니다. 불일치하면 아무 파일도 되돌리지 않습니다. `--inspect`부터 다시 시작해 변경된 목록을 검토하세요. 새 확인값을 자동으로 받아 재시도하지 마세요.
5. 복구 성공 후 `--inspect`에서 남은 게시가 없고 원래 월별 파일이 복원됐는지 확인합니다. 필요한 월만 다시 정제하고, 동기화 후 학습셋 생성을 재개합니다. `--overwrite`로 미완료 게시 검사를 건너뛸 수 없습니다.

#### 정제기 버전을 바꾸기 전후의 복구

버전 전환 전에 게시 작업을 멈추고 각 출력 폴더의 `.publication-pending` 유무를 확인합니다. 미완료 기록이 있으면 먼저 복구합니다. 실패 시 출력 폴더 전체를 숨김 폴더와 함께 별도 작업 위치에 보존하세요. `changes.json`을 수동 편집하거나 `old/`와 `ready/`를 삭제하면 복구 근거가 사라집니다.

| 상황 | 처리 방법 |
| --- | --- |
| 구버전에서 게시 중단 후 업데이트 | 구버전은 기존 파일을 `true`, 새 파일을 `false`로 기록합니다. 기존 파일의 백업이 있거나, 교체 전 파일과 `ready/`의 대기본이 둘 다 남아 있으면 신버전으로 복구할 수 있습니다. 신버전은 첫 복원 전에 이전 판본의 SHA-256을 기록합니다. |
| 구버전이 일부 백업을 원위치에 옮긴 뒤 중단 | `true`인 파일에 백업과 대기본이 모두 없으면 정상 복원과 백업 유실을 구별할 수 없습니다. 원위치 파일이 있더라도 자동 복구를 중단합니다. **구버전으로 강제 재실행하지 마세요.** Drive 버전 기록이나 별도 백업에서 게시 직전 판본을 확인한 뒤, 검증한 원본을 해당 출력 폴더의 `.publication-pending/old/<상대 경로>`에 복사하고 다시 조회·복구합니다. 원본을 확인할 수 없다면 기존 폴더를 보존하고 별도 출력 폴더에 같은 입력과 설정으로 전체 대상 파일을 재생성해 검증합니다. |
| 신버전에서 게시나 복구 중단 후 구버전으로 복귀 | 기존 파일의 SHA-256 문자열이 든 기록은 구버전이 읽지 못합니다. 이미 버전을 되돌렸다면 해당 기록을 지원하는 신버전에서 먼저 조회·복구하고 미완료 기록이 사라진 뒤 구버전을 다시 사용합니다. 해시를 불리언으로 바꾸지 마세요. |

신버전은 기존 파일의 백업 또는 원위치 파일이 기록된 SHA-256과 일치하는지 전체 검사한 뒤 복원합니다. 한 파일이라도 판본을 확인할 수 없으면 남은 백업을 유지합니다. 특히 대전 기준판 게시가 미완료인 동안에는 해당 기준판을 사용하는 월별 학습셋 생성을 보류합니다.

상위 폴더 쓰기 권한은 출력 폴더를 처음 만들 때 필요합니다. 기존 출력 폴더에서는 정제기들이 내부의 `.publish.lock`을 함께 사용합니다. 잠금 파일은 작업이 끝나도 남습니다. 여러 파일의 게시가 완료되면 복구 기록과 백업을 출력 폴더 안의 `.publish-cleanup-<고유 ID>`로 옮긴 뒤 정리합니다. 최초 폴더 생성과 단일 파일 교체도 이름 변경이 끝나면 게시가 확정됩니다. 임시 폴더나 백업 정리만 실패하면 경고에 해당 경로가 남으며, 게시된 결과를 다시 만들 필요가 없습니다. 복사나 교체 자체가 실패하면 원래 오류를 반환합니다.

| 모듈 | 입력과 처리 | 출력 경로 |
| --- | --- | --- |
| `seoul_srtm` | `raw/terrain/srtm/SRTMGL1.003/`의 서울 동서 타일 ZIP과 대여소 기준판별 좌표를 읽습니다. | `processed/bike/seoul/station_elevation/srtm/station_elevation.parquet` 및 원본·정제 폴더의 `manifest.json` |
| `daejeon_srtm` | `regions/daejeon/` 아래 NASA N36E127 타일 ZIP과 타슈 월별 대여소 좌표를 읽습니다. | `regions/daejeon/processed/bike/station_elevation/srtm/station_elevation.parquet` 및 원본·정제 폴더의 `manifest.json` |
| `asos_pressure --region seoul` | `raw/weather/asos/sea_level_pressure/YYYY/`에서 서울 108번 관측소의 해면기압과 품질검사 코드를 읽습니다. | `processed/weather/sea_level_pressure_hourly/YYYY.parquet` 및 `manifest.json` |
| `station_neighbors sd` | 적용 가능한 서울 대여소 좌표 기준판에서 거리순 이웃을 구합니다. | `processed/bike/seoul/mappings/sd/YYYY-MM.parquet` (기준판 월) |
| `station_neighbors od` | 서울 건별 이력에서 월초 이전에 완료된 이동을 양방향으로 합산합니다. | `processed/bike/seoul/mappings/od/YYYY-MM.parquet` (적용 월) |
| `station_dc` | 서울 적용 월 직전 최대 12개월의 대여·반납량으로 수요 상관관계(DC) 이웃을 선정합니다. | 로컬 `data/seoul_dc/v1/YYYY-MM/` (적용 월) |
| `recent_usage` | `processed/bike/seoul/rental_10min/`의 당월 집계와 전월 마지막 한 시간으로 직전 10·30·60분 대여·반납량을 계산합니다. | `processed/bike/seoul/features/recent_usage/YYYY-MM.parquet` |
| `rental_status` | 서울 10분 실적과 정각 재고로 기록·확인된 0건·추정 0건·미확인을 구분합니다. 사후 분석에만 사용합니다. | `processed/bike/seoul/rental_status_10min/v1/YYYY-MM.parquet` |
| `rental_profile` | `processed/bike/seoul/rental_10min/`의 과거 집계로 적용 월의 평소 이용량과 출퇴근 순유입량을 계산합니다. | `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet` |
| `station_capacity` | `raw/bike/seoul/station/`의 CSV·XLSX와 `processed/bike/seoul/station/station_weather_grid_snapshots.csv`를 연결해 대여소별 거치대 수를 정제합니다. | `processed/bike/seoul/station/station_capacity_snapshots.csv` |
| `rental_10min` | `raw/bike/seoul/rental_history/`의 ZIP·CSV에서 대여와 반납을 발생 대여소·시각별로 집계합니다. `--january`로 전년 12월 대여분의 1월 반납을 반영할 수 있습니다. | `processed/bike/seoul/rental_10min/YYYY-MM.parquet` |
| `inventory_hourly` | `raw/bike/seoul/inventory_hourly/`의 ZIP·CSV에서 정각 실측 재고를 읽습니다. | `processed/bike/seoul/inventory/YYYY-MM.parquet` |
| `inventory_recent` | `raw/bike/seoul/inventory_recent/`의 날짜·정각별 API 페이지와 `seoul_bike_inventory_hourly_*.csv`를 합칩니다. | `processed/bike/seoul/inventory_recent/station_inventory_recent.{parquet,csv}` |
| `station_transit_map` | 대여소 좌표와 `raw/transit/seoul/`의 버스 정류장·지하철역 위치 기준판을 반경으로 연결합니다. | `processed/bike/seoul/features/station_transit_map/YYYY.parquet` |
| `transit_ridership_hourly` | `raw/transit/seoul/`에서 정류장·역별 시간 승하차를 정리합니다. 거리 매핑을 지정하면 대여소 주변 승하차도 합산합니다. | `processed/bike/seoul/features/transit_hourly/YYYY.parquet`, `station_transit_hourly/YYYY.parquet` |
| `station_event_map` | `raw/event/seoul/history/`의 문화행사 CSV와 대여소 좌표에서 행사 일정과 거리 매핑을 만듭니다. | `processed/bike/seoul/features/station_events/YYYY/`의 `event_schedule.parquet`, `station_event_venues.parquet` |
| `sdot` | `raw/population/seoul/sdot/`의 주간 관측 CSV, 센서 위치 XLSX와 대여소 위치 기준판을 연결합니다. | `processed/population/seoul/sdot/station_foot_traffic/YYYY-MM/`의 `features.parquet`, `manifest.json` |

교통 승하차 집계 반경은 매핑을 만들 때 지정한 후보 반경 이내여야 합니다. 후보 반경을 기록하지 않은 기존 매핑에서 집계 반경이 확인 가능한 최대 링크 거리를 넘으면 해당 연도 매핑을 다시 생성합니다. 정류장·역 실적과 대여소 주변 집계를 함께 게시하다 중단되면 같은 `--station-map`을 지정해 재실행합니다. 두 파일의 게시가 끝날 때까지 학습셋 생성은 해당 연도의 주변 집계를 사용 가능한 입력으로 표시하지 않습니다.

#### 서울 대여소 간 SD·OD 매핑

두 명령은 각각 `--output-dir` 아래 `sd/`, `od/`에 Parquet과 `manifest.json`을 만듭니다. 원본 ZIP을 로컬로 복사했다면 `--trips`에 로컬 원본 폴더나 ZIP 경로 여러 개를 지정할 수 있습니다.

```powershell
$stations = Join-Path $drive 'processed/bike/seoul/station/station_weather_grid_snapshots.csv'
$maps = Join-Path $drive 'processed/bike/seoul/mappings'
uv run --locked python -m ai_backend.preprocessing.station_neighbors sd `
    --stations "$stations" --output-dir "$maps" --from-month 2022-01 --to-month 2025-12
uv run --locked python -m ai_backend.preprocessing.station_neighbors od `
    --stations "$stations" --output-dir "$maps" --from-month 2022-01 --to-month 2025-12 `
    --trips "$drive/raw/bike/seoul/rental_history" --history-start 2022-01 --history-months 12
```

- **SD**는 예측일에 적용 가능한 최신 기준판 전체를 하나 선택합니다. `available_from`은 기준월 첫날과 게시 다음 날 중 늦은 날입니다. 좌표 변경이 월중이면 그날부터 새 매핑을 씁니다. 자기 자신을 제외하고 반경 2,000m 내 Haversine 거리순으로 최대 20곳을 보관합니다.
- **OD**는 적용 월 첫날의 기준판에 있는 대여소끼리만 연결합니다. `history_start`부터 `history_end`까지 대여하고 적용 월 시작 전에 반납한 서로 다른 대여소 간 이동을 사용합니다. 2022년 1월은 선행 이력이 없어 매핑을 생략하며 2월부터 최대 12개월까지 이력을 늘립니다. 적용 월의 첫날에 사용 가능한 자료인지 실제 수신 시차를 별도로 확인합니다.
- 한 행은 `station_no`에서 본 `neighbor_station_no` 한 곳입니다. OD는 `outbound_count + inbound_count = total_count`로 순위를 매깁니다. `movement_ratio`의 분모인 `station_total`은 순위 제한 전 전체 상대와의 이동 건수입니다. `median_duration_min`은 양방향 이동시간의 중앙값(분)입니다. 두 방식 모두 동률은 상대 대여소 번호 오름차순입니다.
- 기본 조합은 `is_default = true`로 선택합니다. SD는 1km 내 상위 10곳, OD는 이동량 상위 10곳입니다. 후보에서 `rank <= 5` 또는 `rank <= 20`을 지정하고 SD는 `distance_m` 조건을 함께 적용할 수 있습니다. 이웃이 없는 대여소는 매핑 행이 없으므로 학습 키를 기준으로 왼쪽 결합합니다.
- OD는 원본 SHA-256별로 `data/seoul_neighbors/cache/`에 대여 월별 이동 정보를 저장합니다. `--cache-dir`로 위치를 바꿀 수 있습니다. 원본이 빠지거나 같은 월이 중복되면 중단합니다. `--history-months`는 3·6·12·24 중 선택합니다. 실험 조건이나 생성 범위를 바꿀 때는 별도 출력 폴더를 사용합니다.

#### 서울 수요 상관관계(DC) 기준 비교

기본 실행은 확인·추정 0건을 포함하고 두 대여소의 유효 시간이 **누적 720시간 이상**인 경우만 사용합니다. 신규 대여소도 같은 기준을 적용합니다. 공통 표본에서 어느 한쪽의 분산이 0이면 제외합니다. 이웃이 없는 대여소는 매핑 행이 없으므로 학습셋을 연결할 때 해당 DC 피처를 결측으로 유지합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.station_dc --drive-root "$drive" --apply-month 2025-01
```

공유 결과는 `processed/bike/seoul/mappings/dc/YYYY-MM/`에 있습니다. 새 적용 월을 공유 경로에 생성하려면 위 명령에 `--output-dir "$drive/processed/bike/seoul/mappings/dc"`를 추가합니다. 대시보드의 서울 **보유 데이터**에서 DC 매핑·산출용 시간별 이용량·월별 이웃 확보 현황을 각각 확인할 수 있습니다. 세 항목 모두 폴더의 **적용 월**을 표시합니다. 시간별 이용량은 인접한 적용 월끼리 이력이 겹치므로 분석할 적용 월의 파일만 읽습니다.

적용 월 첫날 00시(KST)보다 앞선 거래와 재고만 사용합니다. 예를 들어 2025년 1월에 적용할 이력은 2024년 1~12월입니다. 서울 거래량 비교에만 이력 시작 전 8주까지 추가로 참조합니다. 실제 수신 시각은 따로 검증해야 합니다. 이미 계산한 폴더는 보존하며 재실험은 `--output-dir`로 다른 상위 폴더를 지정합니다.

- `hourly.parquet`에는 적용 월 기준판의 각 대여소와 정각별 대여·반납 건수 및 10분 칸의 상태별 개수를 저장합니다. 미확인이 하나라도 있으면 해당 시간 합계는 NULL입니다. 앞뒤 4주를 참조하는 사후 판정표 v1은 읽지 않습니다. 서울 거래량을 직전 8주 같은 요일·시각과 비교하고, 대여소의 앞뒤 6시간 거래와 시간 양끝의 재고도 마감 전 자료로 제한합니다.
- `neighbors.parquet`은 대여와 반납(`direction`)별로 피어슨 상관계수가 0.5 이상인 이웃을 높은 순으로 최대 10곳 선정합니다. 자신은 제외합니다. 공통 유효 시간(`common_hours`)에서 해당 방향 거래가 1건 이상인 시간을 기준 대여소(`station_active_hours`), 상대 대여소(`neighbor_active_hours`), 양쪽 모두(`both_active_hours`), 한쪽 이상(`either_active_hours`)으로 나누어 기록합니다. 동시 0건 시간은 `both_zero_hours`, 공통 시간 중 그 비율은 `both_zero_ratio`(0~1)입니다. 이 지표들은 점검용이며 선정 순위에 영향을 주지 않습니다.
- `comparison.csv`는 이웃이 한 곳 이상인 대여소 수와 10곳을 채운 대여소 수, 총 연결 수를 보여줍니다. `manifest.json`에 마감 시각·선정 근거·기준판·파일 해시를 남깁니다. 실제 기록만 사용한 결과(`observed`) 및 0건 포함 결과(`with_zeros`)를 24·72·168·720시간별로 비교하려면 위 명령에 `--compare --output-dir data/seoul_dc/comparison`을 추가합니다. 이때 `is_default=true`가 기본 조합입니다. 생성 결과는 자동으로 학습에 적용되지 않습니다.

#### 대전 타슈 대여·반납 10분 집계

[타슈 대여이력](https://www.data.go.kr/data/15137219/fileData.do)의 원본 ZIP 전체를 한 폴더에 두고 실행합니다. Drive 읽기가 불안정하면 원본 파일명을 유지해 로컬 폴더로 복사한 뒤 입력 경로만 바꿉니다.

```powershell
$daejeon = Join-Path $drive 'regions/daejeon'
uv run --locked python -m ai_backend.preprocessing.tashu_10min `
    "$daejeon/raw/bike/rental_history" `
    --output-dir "$daejeon/processed/bike/rental_10min"
```

- 월별 CSV가 겹치면 ZIP 파일명 끝의 공개일이 가장 늦은 판을 사용합니다. 대여 시각과 파일의 월이 다르거나 중간 월이 빠지면 게시 전에 중단합니다. 기본값은 기존 결과를 보존하며, 같은 이름을 교체하려면 `--overwrite`를 지정합니다.
- `YYYY-MM.parquet`의 키는 문자열 `station_no`(예: `ST0011`)와 `bucket_start_kst`입니다. 07:10 행의 `rental_count`와 `return_count`는 07:10 이상 07:20 미만에 각 대여소에서 발생한 건수입니다. 월을 넘긴 반납은 반납 월에 합치며, 마지막 원본 월 이후의 반납은 집계 파일에 넣지 않습니다.
- 관제·정비·시험용으로 분류한 대여소가 출발 또는 도착인 이력은 양쪽 모두 제외합니다. `ST0000`은 두드림 수선 대여소로 추정해 제외했습니다. 원본 갱신 시 코드의 `INTERNAL` 목록을 재확인합니다.
- 반납 시각이 대여보다 이르면 유효한 대여는 유지하고 반납만 제외합니다. 이 반납은 `invalid_events`의 반납 오류에 포함되며 월 경계 반납 건수에서 빠집니다. 대여와 반납이 같은 시각이면 두 기록을 모두 집계합니다.
- 양쪽 모두 기록이 없는 구간은 생략합니다. `manifest.json`에 원본·산출물 해시, 월별 건수, 제외 기준, 월 경계 이동, 도시 전체에서 12시간 이상 대여가 기록되지 않은 구간을 보관합니다. 빈 구간은 운영·수집 확인 전까지 0건으로 해석하지 않습니다.

#### 대전 타슈 모델 C 정답

대전 10분 실적에서 예측 시각별 기본 두 구간 또는 확장 세 구간의 실제 대여량·반납량을 계산합니다. 입력은 공유 Drive 또는 해시가 같은 로컬 복사본을 사용합니다. 출력에는 아직 존재하지 않는 디렉터리를 지정합니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_targets `
    --trips "$bike/rental_10min" `
    --output "data/daejeon_targets/model_c_recorded_v1"
```

기록 기반 A의 120분 정답은 내부 ID와 실적 보유 여부에 따라 준비합니다.

- **내부 ID, 60분 기준 정답과 필요한 10분 실적이 모두 있는 경우** 월별 생성기가 기존 v1 정답의 첫 두 구간을 유지하고 60~120분을 계산합니다. `station_identity_v1`과 `station_rekey_v1`은 같은 거래 판본이어야 합니다. 같은 분할에서 다음 달에 번호가 바뀐 대여소는 내부 ID가 같을 때만 실기록을 연결합니다.
- **내부 ID가 없는 경우** 실적이 있는 PC에서 아래 명령으로 세 구간을 미리 생성합니다. 검증한 출력 폴더 전체를 Drive의 `regions/daejeon/processed/bike/targets/model_c_recorded_v1_120m-v2/`에 배치합니다. 최상위 `manifest.json`과 월별 `YYYY-MM/targets.parquet`, `YYYY-MM/manifest.json`을 함께 보존하고 기존 v1 폴더는 유지합니다.
- **내부 ID는 있지만 60분 기준 정답, 필요한 실적 파일 또는 실적 명세가 없는 경우** 같은 내부 ID 판본으로 미리 만든 120분 정답을 위 경로에서 읽습니다. 빈 `rental_10min/` 폴더만 있어도 동일하게 처리합니다. 최상위 명세의 월별 해시와 실제 파일이 다르면 생성을 중단합니다. 추정 0건을 사용하는 B·C에는 내부 ID, 60분 기준 정답과 V4 판정용 거래 이력이 필요합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_targets `
    --trips "$bike/rental_10min" `
    --max-minutes 120 `
    --output "data/daejeon_targets/model_c_recorded_v1_120m-v2"
```

월말 대여소 번호 변경이나 분할 경계의 공백 처리 수정 사항은 새로 계산한 정답에 적용됩니다. 기존 보정본이나 사전 생성 정답을 사용 중이라면 해당 월을 새 폴더에서 다시 정제하고 검증한 뒤 학습셋을 생성합니다.

- 공유 결과는 대전 지역의 `processed/bike/targets/model_c_recorded_v1/YYYY-MM/targets.parquet`입니다. 키는 `station_no × prediction_at_kst`입니다. 08:30 행에는 08:30~09:00과 09:00~09:30의 대여·반납 건수가 각각 들어갑니다. 각 구간은 시작 시각을 포함합니다.
- `recorded` 기준에서는 해당 구간의 10분 실적 3칸(60~120분은 6칸)이 모두 있어야 합니다. 기록된 대여 0건이나 반납 0건은 유지합니다. 칸이 비었거나 도시 전체 대여 공백과 겹치면 해당 구간만 NULL입니다. 모든 구간이 미확인이면 행을 생략합니다. 피처와 결합할 때 타깃별 유효 행을 사용하고 미확인 정답을 0으로 바꾸지 않습니다.
- 같은 분할의 다음 달 첫 50분(120분 확장 시 110분)까지 읽습니다. 학습(~2025-06), 검증(2025-07~12), 독립 테스트(2026-01~06), 보류(2026-07~10) 사이로 정답이 넘어가지 않습니다. 월별 manifest에 기준·입력 해시·타깃별 유효 수와 0건 수·평균을 남깁니다.
- `training_coverage.json`은 학습 월에 한해 예측 시각의 시간대와 전월 이용량 수준별 표본을 제공합니다. 분모는 해당 월에 실적 또는 정답이 있는 대여소의 달력상 10분 칸입니다. 실제 운영시간 대비 비율을 구하려면 별도의 운영 이력이 필요합니다.

#### 대전 타슈 최근 대여·반납량

10분 집계와 같은 폴더의 `manifest.json`을 읽어 전체 기간을 월별로 정제합니다. 기존 결과를 교체할 때만 `--overwrite`를 붙입니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_recent_usage `
    --trips "$bike/rental_10min" `
    --output "$bike/features/recent_usage"
```

- `YYYY-MM.parquet`의 키는 `station_no × prediction_at_kst`입니다. 예측 시각 08:30에 `rental_last_10m`과 `return_last_10m`은 08:20 이상 08:30 미만의 건수입니다. 30분은 08:00부터, 60분은 07:30부터 같은 방식으로 합산합니다. 월초에는 전월 마지막 한 시간도 읽습니다.
- 직전 이용량은 예측 시각 전의 기록만 사용합니다. 이후에 확인한 도시 대여 공백으로 과거 반납을 삭제하지 않습니다. 이전 10분 실적이 없으면 행을 생략하고 직전 3칸 또는 6칸이 모두 관측되지 않았으면 해당 구간 합계는 NULL입니다.
- 첫 달의 유일한 거래가 마지막 날 23:50 구간에 있으면 그달에는 예측 시각이 없어 빈 Parquet을 저장합니다. 생성 기록에는 `rows: 0`과 시작·종료 시각 `null`을 남기고, 다음 달 00:00의 직전 10분 이용량에 해당 거래를 반영합니다.
- 기존 타슈 정답과 최근 이용량은 새 기준으로 다시 생성하세요. 정답은 해당 학습·검증·테스트 구간이 끝나기 전까지, 평소 이용량은 적용 월초까지 이미 12시간을 채운 공백만 제외합니다. 월별 생성에서 정답과 최근 이용량의 `gap_policy`를 검사합니다.
- 이 값은 과거 거래 이력으로 재구성한 실적입니다. 운영 시점에 같은 입력을 받을 수 있는지와 이벤트 도착 지연을 확인하기 전에는 실시간 예측에서 사용 가능한 피처로 간주하지 않습니다.

#### 대전 타슈 평소 대여·반납량

새 대전 학습셋은 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`의 월별 Parquet와 `manifest.json`을 읽습니다. 각 이력 월의 말까지 V4로 빈 칸을 판정하고, 적용 월 전월 기준의 내부 ID로 과거 장소를 연결합니다. 이전 84일의 활동을 참조하는 V4 판정과 최대 56일의 평균 계산 기간을 구분합니다. 대전 전체 대여 공백은 제외합니다. 미확인 칸은 0으로 채우지 않습니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v1"
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v2" --include-120m
```

새 출력 폴더에만 저장합니다. 10분은 `sample_count`, `estimated_zero_ratio_10min`을 사용하고 30분은 `sample_count_*`, `estimated_zero_ratio_*`에 `0_30`, `30_60`, `60_90`을 붙입니다. 평균과 표본 수·비율은 각각 선택할 수 있습니다.

`--include-120m`은 B v2를 생성합니다. 기존 열과 60~90분 통계를 보존하고 기준 시각 60분 후부터 120분 후 직전까지의 대여·반납·순유입 평균, 표본 수, 추정 0건 비율을 추가합니다. 같은 과거 날짜의 10분 칸 6개가 모두 유효해야 한 표본으로 셉니다. 2회 중 총 3칸을 추정했다면 비율은 3/12입니다. 표본이 없으면 표본 수는 0이고 나머지 네 값은 결측입니다.

공유할 때는 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`에 월별 Parquet와 `manifest.json`을 함께 둡니다. 보유 데이터 목록에는 B v1과 v2가 별도로 표시됩니다. 월별 생성과 워크플로우에서는 v2를 사용합니다. 파일이나 필수 열이 없으면 평소 이용량 항목에 사유를 표시합니다. 이전 학습셋의 조회는 계속 지원합니다.

##### 기존 기록 기반 A 재현

대전 10분 집계와 해당 폴더의 `manifest.json`을 함께 사용합니다. 원본 월과 해시를 검사한 뒤 첫 달을 제외한 적용 월마다 한 파일을 만듭니다. 기존 결과 교체 시에만 `--overwrite`를 사용합니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_rental_profile `
    --trips "$bike/rental_10min" `
    --output "$bike/features/rental_profile"
```

- `YYYY-MM.parquet`은 적용 월 1일 00시(KST) 직전 최대 56일의 실적을 사용합니다. 월별 키는 `station_no`, `weekday`(월=1~일=7), `slot_10min`(00:00=0~23:50=143)입니다. 대전 전체 대여 공백은 입력 manifest의 구간을 제외합니다.
- `avg_rental_10min`, `avg_return_10min`은 기록된 10분 구간의 평균입니다. `commute_net_inflow`는 서울과 같은 평일 07~09시, 17~19시 각 시간대의 10분당 순반납량입니다. 출퇴근 외 관측 구간은 0입니다.
- `0_30`, `30_60`, `60_90`별로 시작 시각을 옮겨 연속 세 칸이 모두 기록된 경우만 30분 합계를 구합니다. `avg_rental_*`, `avg_return_*`, `avg_net_inflow_*`는 각각 대여량, 반납량, 반납−대여의 평균입니다. 자정을 넘기면 다음 요일의 실적을 사용하되 적용 월의 실적은 제외합니다.
- `sample_count`와 `sample_count_*`는 각각 10분과 각 30분의 관측 표본 수입니다. 표본이 없으면 해당 평균은 NULL이고 모든 표본이 없으면 행을 생략합니다. 학습셋 결합 시 LEFT JOIN으로 누락을 보존하세요. 운영·수집 근거가 없어 거래가 기록된 구간에 한정한 평균이므로 저이용 구간의 실제 평균보다 높을 수 있습니다.

#### 대전 타슈 대여소 기준정보

월별 추정 위치와 10분 실적을 대조합니다. 공식 대여소 목록은 기준일별로 별도 저장합니다. 아래 명령은 Drive의 기존 51개월 집계와 2026년 기준일 두 개를 사용합니다.

```powershell
$daejeon = Join-Path $drive 'regions/daejeon'
$bike = Join-Path $daejeon 'processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_stations `
    --locations "$bike/station/station_weather_grid_snapshots.csv" `
    --mapping "$bike/station/weather_cell_mapping.csv" `
    --trips "$bike/rental_10min" `
    --city "$daejeon/raw/bike/station/2026-06-24/대전광역시_공영자전거(타슈) 위치 현황_20260624.csv" `
    --nationwide "$drive/raw/bike/nationwide/station/2026-11-28/daejeon" `
    --output "$bike/station_basics"
```

- `monthly/monthly.parquet`은 `snapshot_month × station_no`별 추정 위치, 기상 격자, 이전 위치와의 거리(m), 해당 월에 관측된 이용 근거를 담습니다. `has_location`과 `has_events`는 독립적입니다. 기록이 없는 월을 운영 중단이나 이용 0건으로 해석하지 않습니다.
- 월별 값은 해당 월 전체를 사용합니다. `month_end_exclusive_kst` 이전 예측에 사용하지 않으며, 실제 공개일은 별도 확인이 필요합니다. 월간 합계와 마지막 이용 시각은 검사용입니다.
- `reference/reference.parquet`은 `source × reference_date × station_no`별 공식 목록입니다. 예정 운영시간은 실제 운영 증거가 아닙니다. 두 자료 모두 거치대 수(`rack_count`)는 미확인이므로 NULL입니다.
- `manifest.json`에 입력과 결과 해시, 결측 수, 수집 공백 및 제외 기준을 남깁니다. 기존 정제본 교체 시에만 `--overwrite`를 사용합니다.

#### 대전 타슈 월별 거리 이웃 (SD)

[거리 매핑 모듈](src/ai_backend/preprocessing/daejeon_sd.py)은 `station_basics`의 manifest와 월별 좌표 해시를 대조합니다. 기존 결과를 보호하기 위해 새 출력 폴더를 지정합니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_sd `
    --stations "$bike/station_basics" `
    --output "data/daejeon/mappings/sd" `
    --from-month 2022-08 --to-month 2026-10
```

- 파일명 `YYYY-MM.parquet`은 적용 월입니다. 한 행의 키는 `apply_month × station_no × neighbor_station_no`입니다. 직전 달(`snapshot_month`) 거래에서 추정한 위치를 사용합니다. 2022-08은 선행 이력이 없어 manifest에만 표시합니다. 당시 원본 공개 시각은 확인되지 않았습니다.
- 자기 자신과 내부용 7개 ID를 제외하고 Haversine 거리(`distance_m`) 2km 이내에서 20곳까지 저장합니다. 같은 거리에서는 이웃 ID순으로 순위(`rank`)를 정합니다. 1km 이내 10위까지 `is_default=true`입니다.
- `manifest.json`에 월별 후보·기본 연결 수와 해시를 기록합니다. 기준판에서 좌표가 없는 ID, 2km 이내 후보가 없는 ID, 1km 이내 기본 이웃이 없는 ID를 구분합니다. 이 결과는 거리 관계만 담고 있습니다. 최근 이용량 합계는 학습셋 생성 시 결합합니다.

#### 대전 타슈 월별 이동 이웃 (OD)

[OD 정제 모듈](src/ai_backend/preprocessing/daejeon_od.py)은 출발과 도착이 연결된 원본 ZIP을 읽습니다. `--trips`는 원본 판본과 내부 대여소 제외 기준을 대조할 10분 집계 manifest 폴더입니다. Drive 대신 동일한 원본과 manifest의 로컬 복사본도 사용할 수 있습니다. 출력은 새 폴더를 지정합니다.

```powershell
$daejeon = Join-Path $drive 'regions/daejeon'
uv run --locked python -m ai_backend.preprocessing.daejeon_od `
    --folder "$daejeon/raw/bike/rental_history" `
    --trips "$daejeon/processed/bike/rental_10min" `
    --output "data/daejeon/mappings/od" `
    --from-month 2022-08 --to-month 2026-10
```

- 파일명 `YYYY-MM.parquet`은 적용 월입니다. 직전 최대 12개월에 출발해 적용 월 1일 00시 KST 전에 반납된 이동만 집계합니다. 첫 달은 이력이 없어 manifest에만 표시합니다. 실제 당시 원본의 공개 여부는 별도 확인이 필요합니다.
- 내부용 ID 7곳이 한쪽이라도 포함된 이동, 동일 장소 ID로 반납한 이동, ID나 시각이 유효하지 않은 이동은 제외합니다. 거리 제한과 좌표 유무는 적용하지 않습니다. 과거 이동만으로 현재 운영을 보장할 수 없습니다.
- 키는 `apply_month × station_no × neighbor_station_no`입니다. 유출·유입 합계가 큰 순으로 최대 20곳을 저장하며 동률은 이웃 ID순입니다. 10위까지 `is_default=true`입니다. `movement_ratio`의 분모는 후보를 자르기 전 기준 대여소의 전체 유효 양방향 이동량입니다. `median_duration_min`은 두 방향의 건별 이동시간을 합친 중앙값(분)입니다.
- `manifest.json`은 원본·결과 해시, 월별 제외 집계, 참조 기간과 마감 시각, 유효 이동 건수 및 이웃 수를 기록합니다. 같은 이동이 여러 적용 월에 포함될 수 있습니다.

#### 대전 타슈 활동 분포 분석

[분석 스크립트](scripts/daejeon_activity.py)는 학습 기간(2022-08~2025-06)의 10분 실적과 manifest를 읽습니다. 도시 전체 대여 공백이 일부라도 걸친 날짜는 제외합니다. 출력은 새 폴더를 지정합니다.

```powershell
uv run --locked python scripts/daejeon_activity.py `
    "$drive/regions/daejeon/processed/bike/rental_10min" `
    "data/daejeon/activity"
```

- `stations.csv`와 `station_hour.csv`는 대여소별 활동일·무기록 구간과 시간대별 거래 기록률입니다. `summary.csv`, `hourly.csv`, `gap_distribution.csv`, `active_days.csv`, `weekly.csv`에 그룹 요약과 분포를 저장합니다. `manifest.json`에 분석 기간·제외일·해시를 기록합니다.
- [해석 기준](daejeon.md#3단계-사전-분석-결과-2026-12-15)을 참고하세요. 기간 전체를 사용한 탐색용 통계이며 학습 피처나 0건 판정표에 직접 사용하지 않습니다.

#### 대전 타슈 DC용 차등 0건 추정 실험

[대전 추정 모듈](src/ai_backend/preprocessing/daejeon_rental_status.py)은 대여소 간 수요 상관관계(DC)를 연구하기 위한 사후 분석용입니다. 과거 10분 실적은 그대로 보존합니다. 출력은 새 로컬 폴더를 지정합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_rental_status `
    --trips "$drive/regions/daejeon/processed/bike/rental_10min" `
    --output "data/daejeon/rental_status_10min/v1" `
    --from-month 2022-08 --to-month 2025-06
```

- 파일명은 거래가 발생한 월입니다. 각 월의 마지막 날까지 확인한 거래로 판정값을 고정합니다. 다음 달 이후의 DC 이웃 선정 실험에만 쓰고, 예측 시점의 최근 이용량·학습 정답에 사용하지 않습니다. 원본 공개 시차는 미확인입니다.
- 월별로 한 번이라도 기록된 대여소에 대해 `station_no × bucket_start_kst`마다 V3와 V4의 상태와 대여·반납량을 따로 저장합니다. `observed`는 원래 기록, `estimated_zero`는 양쪽 0건 추정, `unknown`은 NULL입니다. 알려진 도시 공백 안은 미확인으로 두고 그 구간을 건너 거래를 찾지 않습니다.
- 판정 당일을 제외하고 이후 최대 28일과 직전 날짜를 합쳐 56일을 비교합니다. 월 경계 및 장애일로 빠진 날은 최대 84일 전까지 거슬러 보충합니다. 도시 대여·반납 각각이 양수이고 같은 요일·10분 시각 8일 중앙값의 10% 이상이어야 합니다. 필요한 날짜가 부족하면 해당 조건은 통과할 수 없습니다.
- V3은 비교일 56일간 기록된 대여와 반납의 합계를 56으로 나눕니다. 하루 10건 미만은 전후 각각 12시간, 10건 이상 50건 미만은 6시간, 50건 이상은 3시간 안에 거래가 있어야 합니다. V4는 같은 조건에 56일 중 활동일 하한 28·42·49일을 각각 추가합니다. 신규·저이용 대여소는 기록 부족으로 등급이 낮게 잡힐 수 있습니다.
- `summary.csv`와 `comparison.csv`에서 실제 거래만 쓴 V0, 일괄 전후 3시간(V1)·6시간(V2), 차등 V3·V4를 비교합니다. `empty`는 알려진 공백을 뺀 빈 칸 수입니다. `complete_hours`는 10분 여섯 칸이 확보된 대여소·정각 수입니다. `masked_as_zero_pct`는 실제 거래 칸을 한 번에 하나씩 숨겨 도시 합계에서도 뺐을 때 0건으로 추정한 비율입니다. 실제 빈 칸의 정답은 알 수 없습니다.

#### 대전 타슈 DC용 시간별 이용량

[시간별 집계 모듈](src/ai_backend/preprocessing/daejeon_demand_hourly.py)은 3단계 판정 폴더의 월별 Parquet, `comparison.csv`, `manifest.json`을 읽습니다. 출력은 새 로컬 폴더를 사용합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_demand_hourly `
    --status "data/daejeon/rental_status_10min/v1" `
    --output "data/daejeon/features/demand_hourly" `
    --from-month 2022-08 --to-month 2025-06
```

- 거래 월별 `YYYY-MM.parquet` 한 파일에서 `station_no × hour_start_kst`로 조회합니다. 08시 행은 08:00 이상 09:00 미만의 대여·반납 합계(건)입니다. 거래 월 다음 달부터 과거 DC 이웃 선정 실험에만 사용합니다.
- `rental_count_v0`·`return_count_v0`는 실기록 6칸이 있어야 합니다. `v3`·`v4`는 각 방식에서 실제 기록과 추정 0건을 합쳐 6칸을 채워야 합니다. 미확인이 한 칸이라도 있으면 해당 방식의 두 합계가 NULL입니다. 누락·중복 키는 입력 오류로 처리합니다.
- `recorded_slots`는 공통 실기록 칸 수입니다. `estimated_zero_slots_v3`·`unknown_slots_v3`와 V4의 대응 열은 추정·미확인 칸 수입니다. 추정 칸 수가 6이면 합계는 양쪽 모두 0이며, 후속 실험에서 이 시간만 따로 제외할 수 있습니다.
- 각 방식의 유효 시간 수를 3단계 비교표와 대조합니다. 월별 마감 시각·해시·행 수·유효 시간 수·6칸 전부를 추정한 시간 수는 출력 `manifest.json`에 남깁니다.
- 월별 `trip_checksums`가 없는 구형 판정표는 해당 월 1일에서 84일 전이 속한 달부터 해당 월까지의 거래 해시만 복원합니다. 이전 방식으로 만든 시간별 집계에 더 오래된 거래가 포함되어 있다면 해당 집계를 새 폴더에 다시 생성하세요.

#### 대전 타슈 DC 이웃 비교 실험

[5단계 비교 모듈](src/ai_backend/preprocessing/daejeon_dc.py)은 4단계 시간별 집계와 타슈 10분 실적의 월별 Parquet 및 각 폴더의 `manifest.json`을 읽습니다. 두 입력 모두 로컬에 준비하고 출력은 새 경로를 지정합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_dc `
    --hourly "data/daejeon_hourly_20261215/features/demand_hourly" `
    --trips "data/tashu_10min_20261209/published" `
    --output "data/daejeon_dc_experiment" `
    --from-month 2025-01 --to-month 2025-06
```

- 두 월 인자는 이웃을 적용할 월입니다. 2022-09~2025-06 안에서 각 월 직전 최대 12개월을 사용합니다. 직전 달 실기록 대여소를 양쪽 후보로 고정하고 내부 ID 7개와 자기 자신을 뺍니다. 일평균 대여·반납 합은 전월 중 도시 공백이 닿은 날짜를 제외하고 계산합니다.
- 1~4번은 V0, 5~8번은 V3, 9~12번은 V3 동시 추정 제외, 13~16번은 V4, 17~20번은 V4 동시 추정 제외입니다. 각 묶음에서 최소 공통 시간은 24·72·168·720 순입니다. 제외 조건은 양쪽 모두 6칸 전체가 추정인 시간만 뺍니다. 대여·반납 각각 공통 시간에서 Pearson 계수 0.5 이상인 최대 10곳을 선택합니다.
- `report.html`에서 방향·이용량·조건을 바꿔 볼 수 있습니다. `summary.csv`는 월별 전체, `tiers.csv`는 월별 이용량 그룹, `aggregate.csv`는 전체 기간을 원래 표본으로 합친 결과입니다. 월별 폴더의 `neighbors.parquet`은 선택된 연결, `station_metrics.parquet`은 이웃이 없는 곳을 포함한 대여소별 결과입니다. 전월 유사도는 두 달 모두 대상인 곳 중 최소 한 달에 이웃이 있는 경우의 Jaccard 평균입니다.
- 비교용 산출물은 로컬에만 저장합니다. 이웃이 없는 경우와 거래가 0건인 경우를 구분합니다. 기준별 결과와 제약은 [대전 작업 기록](daejeon.md)에 있습니다.

#### 대전 타슈 DC 11번과 19번 재검토

같은 모듈에 `--review`를 지정하면 11번(V3)과 19번(V4)만 결과에 남깁니다. 둘 다 두 대여소의 6칸이 전부 추정인 시간을 제외하고 공통 168시간 이상에서 계산합니다. 이전 달과의 유사도를 구하려면 적용 월을 연속해서 실행합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_dc --review `
    --hourly "data/daejeon_hourly_20261215/features/demand_hourly" `
    --trips "data/tashu_10min_20261209/published" `
    --output "data/daejeon_dc_review" `
    --from-month 2022-09 --to-month 2025-06
```

- `report.html`의 공통 표본 비교와 `paired.csv`는 같은 대여소·월에서 두 조건 모두 전월 유사도를 구할 수 있는 경우만 비교합니다. 확보율은 각각 전월 실적이 있는 전체 대여소 기준입니다. 연도와 계절은 적용 월 기준입니다.
- `exclusive.csv`는 한 조건에서만 이웃이 생긴 대여소·월의 연결을 담습니다. 양쪽에 이웃이 있지만 구성만 다른 경우는 제외합니다. 같은 대여소가 여러 달 등장할 수 있습니다.
- 이 결과는 학습 기간 중의 기준 검토용입니다. 기존 20개 조건 실험 폴더와 구분하고 모델 학습·검증용 정답은 유지합니다.

#### 대전 타슈 19번 기준 월별 DC 매핑

[대전 DC 매핑 모듈](src/ai_backend/preprocessing/daejeon_dc_mapping.py)은 재검토에서 선택한 19번만 저장합니다. 5·6단계 비교 실험의 학습 기간 제한은 유지합니다. 아래 명령은 기존 2022-08~2025-06 시간별 집계가 있을 때 이어서 15개월분을 준비하고 50개 적용 월을 계산합니다. 이미 생성된 입력은 해당 단계를 생략하고 재실행 결과는 새 폴더에 저장합니다.

```powershell
$trips = "data/tashu_10min_20261209/published"
$dc = "data/daejeon_dc_20261215"
uv run --locked python -m ai_backend.preprocessing.daejeon_rental_status `
    --trips "$trips" --output "$dc/rental_status_10min" `
    --from-month 2025-07 --to-month 2026-09
uv run --locked python -m ai_backend.preprocessing.daejeon_demand_hourly `
    --status "$dc/rental_status_10min" --output "$dc/features/demand_hourly" `
    --from-month 2025-07 --to-month 2026-09
uv run --locked python -m ai_backend.preprocessing.daejeon_dc_mapping `
    --hourly "data/daejeon_hourly_20261215/features/demand_hourly" "$dc/features/demand_hourly" `
    --trips "$trips" --output "$dc/mappings/dc" `
    --from-month 2022-09 --to-month 2026-10
```

- `--hourly`에는 거래 월이 겹치지 않는 시간별 집계 폴더를 하나 이상 지정합니다. 적용 월 직전 최대 12개월을 사용하며 최초 거래 월은 2022-08입니다. 2026-10 매핑에는 2025-10~2026-09 거래를 사용합니다.
- 직전 달 실기록이 있는 두 대여소의 V4 공통 시간에서 양쪽 모두 여섯 칸 전부를 추정한 시간은 뺍니다. 방향별 공통 168시간 이상, Pearson 0.5 이상, 상위 10곳까지이며 동률이면 공통 시간 내림차순, 이웃 ID 오름차순입니다.
- `mappings/dc/YYYY-MM/neighbors.parquet`은 `apply_month × station_no × direction × neighbor_station_no`별 연결입니다. 대여는 `rental`, 반납은 `return`입니다. `is_default`는 19번 매핑 안의 선택 여부입니다. 이웃이 없으면 연결 행이 없고 추후 집계 시 결측을 유지합니다.
- 각 월의 `comparison.csv`와 `manifest.json`에 모집단·연결 수, 마감 및 입력·출력 해시를 남깁니다. 거래 월별 시간 자료는 입력으로 보존합니다. 상위 폴더의 `summary.csv`와 `manifest.json`에서 전체 결과를 확인합니다. 기존 서울 DC 학습 코드는 서울용 720시간 규칙을 사용합니다.

#### 대전 NASA SRTM 고도 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_srtm --drive-root "$drive"
```

`$drive`는 `bike-ai` 루트입니다. 대전은 `regions/daejeon/` 아래 `raw/terrain/srtm/SRTMGL1.003/N36E127.SRTMGL1.hgt.zip`과 `processed/bike/station_basics/monthly/monthly.parquet` 및 기준판 검증 기록을 사용합니다. 대여소 ID의 앞자리 0과 내부용 제외 표시를 유지합니다. 대전 월별 학습셋은 기준판과 검증 기록을 임시 폴더에 복사하고 학습셋 출처에 기록할 SHA-256과 대조합니다. 격자와 고도는 같은 사본으로 계산하고, 복사 중 판본이 달라지면 생성을 중단합니다. 각 기준월의 위치에 가장 가까운 표본을 골라 `elevation_m`에 저장하고, 같은 거리면 남쪽·동쪽 표본을 선택합니다. 좌표나 고도가 없는 경우 `elevation_status`에 사유를 남깁니다.

거래로 추정한 좌표는 다음 달 1일부터 적용합니다. 당시 원본 공개 시각은 확인되지 않았습니다. 동일한 결과는 재사용하고 입력 또는 결과가 달라지면 기존 파일을 덮어쓰지 않습니다. 대전 보유 데이터에서 원본과 정제본을 조회할 수 있습니다.

#### 서울 NASA SRTM 고도 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.seoul_srtm --drive-root "$drive"
```

[SRTMGL1 V003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003)의 `N37E126.SRTMGL1.hgt.zip`과 `N37E127.SRTMGL1.hgt.zip`을 그대로 사용합니다. `processed/bike/seoul/station/station_weather_grid_snapshots.csv`의 기준월·대여소 번호별로 가장 가까운 표본의 고도(m)를 추출합니다. `available_from`은 기준월 첫날과 게시 다음 날 중 늦은 날짜입니다. 원본 결측(-32768), 잘못된 좌표, 범위 밖 좌표는 고도를 NULL로 두고 `elevation_status`로 구분합니다.

기존 결과와 내용이 다르면 덮어쓰지 않습니다. 새 기준판을 추가할 때는 별도 작업 폴더에 같은 입력 경로를 구성해 재생성하고 비교하세요.

서울 월별 학습셋이나 워크플로우에서 **NASA SRTM 대여소 고도 (m)** 를 선택하면 `srtm_elevation_m` 열을 추가합니다. 기본값은 선택 해제이며 CLI 피처 ID는 `srtm_elevation`입니다. 예측일에 유효한 기준월·적용 시작일·대여소 번호가 모두 일치하는 정제값만 사용합니다. 고도가 없는 대여소는 NULL로 두고, 해당 월에 유효한 값이 하나도 없으면 선택할 수 없습니다.

#### 서울 ASOS 해면기압 정제

서울 108번 관측소의 CP949 원본을 관측 연도별로 보관합니다. 각 행의 키는 관측소 번호와 한국 시각 정각입니다. 서울과 대전은 아래의 같은 품질검사 규칙을 사용합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.asos_pressure --region seoul `
    "$drive/raw/weather/asos/sea_level_pressure" `
    --output-dir "$drive/processed/weather/sea_level_pressure_hourly" `
    --through-date 2026-12-13
```

2026년 12월 13일 원본은 09시까지입니다. 이날 10~23시는 `manifest.json`의 누락 시각에 기록됩니다. 보유 데이터에서 ‘서울 ASOS 시간별 해면기압 원본’과 ‘서울 시간별 해면기압’으로 확인할 수 있습니다.

서울 **데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 **서울 해면기압 (ASOS · 1시간 지연)** 을 선택하면 서울 108번 관측소의 `sea_level_pressure_hpa` 한 열을 모든 대여소에 공통으로 붙입니다. 격자 날씨와 독립적으로 선택할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features pressure
```

기압 관측값은 관측 1시간 뒤부터 다음 정각 전까지 사용한다고 가정합니다. 07:00~07:50 예측에는 06:00 관측값을, 08:00 예측에는 07:00 관측값을 사용합니다. 1월 1일 첫 한 시간은 전년도 12월 31일 23시를 참조합니다. 해당 정각에 유효한 값이 없으면 바로 한 시간 전의 원본을 확인하고, 이 값도 없으면 NULL로 둡니다. 실제 수신 시각은 원본에 없으므로 운영 전 수신 지연을 확인하세요.

학습셋 `manifest.json`의 `pressure_release`에 `hourly_lag`, 지연 시간 60분과 `previous_hour_v1`을 기록합니다. 기존 일별 기압 학습셋은 새 폴더에서 다시 생성하세요. Prefect는 기압 기준이 다르면 기존 결과를 재사용하지 않습니다.

#### 대전 ASOS 해면기압 정제

대전 133번 지점의 CP949 원본 `YYYY/OBS_ASOS_TIM_*.csv`를 읽어 KST 연도별 Parquet과 `manifest.json`을 생성합니다. `--through-date`는 누락을 점검할 마지막 날입니다. 생략하면 마지막 관측 시각까지 확인합니다. 기존 결과를 교체할 때만 `--overwrite`를 사용합니다.

```powershell
$daejeon = Join-Path $drive 'regions/daejeon'
uv run --locked python -m ai_backend.preprocessing.daejeon_pressure `
    "$daejeon/raw/weather/asos/sea_level_pressure" `
    --output-dir "$daejeon/processed/weather/sea_level_pressure_hourly" `
    --through-date 2026-12-13
```

- 한 행은 `station_id × observed_at_kst`입니다. `station_id`는 기상 관측소 번호입니다. 대전 전체 대여소에서 같은 시각의 해면기압을 공유합니다. 관측 시각과 실제 공개 시각은 학습셋 결합 시 구분합니다.
- `sea_level_pressure_qc`는 원본 코드이며 공란은 NULL입니다. QC 0은 `normal`, 공란은 `unflagged`로 구별합니다. 두 경우에 한해 프로젝트의 보조 검사 범위인 900~1,100 hPa 안의 값을 `sea_level_pressure_hpa`에 저장합니다.
- `pressure_status`가 `error`(1), `missing`(9), `unknown_qc`(기타 코드), `invalid_value`(빈 값·비수치·범위 밖)이면 기압은 NULL입니다. 보간 없이 저장하고 행 자체가 없는 정각은 manifest의 `absent_hours_kst`에 기록합니다. 동일한 중복은 한 행으로 합치고 기압이나 QC가 다르면 처리를 중단합니다.

#### 대전 초단기실황 시간별 정제

기상자료개방포털의 대전 ZIP(`raw/weather/YYYY/*.zip`)과 대여소 격자 매핑을 사용합니다. 기본 원본 범위는 UTC 2022-07-01 00시 이상 2026-12-01 00시 미만입니다. 다른 기간은 입력 ZIP 전체에 맞춰 `--start-utc`, `--end-utc`로 지정합니다.

```powershell
$daejeon = Join-Path $drive 'regions/daejeon'
uv run --locked python -m ai_backend.preprocessing.daejeon_weather `
    "$daejeon/raw/weather" `
    --mapping "$daejeon/processed/bike/station/weather_cell_mapping.csv" `
    --output-dir "$daejeon/processed/weather/observation_hourly"
```

- KST 연도별 `YYYY.parquet`의 키는 `nx, ny, observed_at_kst`입니다. 대여소 격자와 관측 격자(`weather_nx, weather_ny`)가 다르면 `is_proxy`가 참입니다. 관측 시각은 실제 발표 시각과 구분합니다.
- 기온(°C), 1시간 강수량(mm), 습도(%), 풍속(m/s), 강수형태 코드가 한 행에 들어갑니다. 기온 −50과 나머지 요소 −1은 NULL로 처리하고 동일한 중복은 한 번만 반영합니다. 시간 행 누락이나 중복값 충돌 시 게시를 중단합니다.
- `manifest.json`에 입력·출력 해시, 매핑, 중복 수, 대체 격자 적용 전과 적용 후의 결측 수를 남깁니다. 기존 파일은 기본적으로 보존하며 재생성할 때만 `--overwrite`를 지정합니다.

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

압축 JSON 페이지와 7일 CSV에 기록된 관측을 합쳐 `station_no`, `observed_at_kst`, `stock_count` 세 열을 Parquet과 CSV로 저장합니다. **서울 → 보유 데이터 → 따릉이 시간별 재고 API 통합본**에서 두 형식과 실제 관측 구간을 확인할 수 있습니다. 중간에 수집하지 않은 시간은 비워 둡니다. 대여소 번호는 API 응답의 대여소명 앞에서 가져옵니다. 동일한 관측의 중복은 한 행으로 합치고, 값이 충돌하면 저장을 중단합니다. 입력을 갱신해 기존 결과를 교체하려면 `--overwrite`를 사용합니다. `observed_at_kst`는 재고 관측 시각입니다. 과거 학습 피처로 사용할 때는 예측 시각에 해당 재고를 확인할 수 있었는지 확인합니다.

#### 서울 10분 이용량과 0건 판정

공유 Drive의 `bike-ai`를 `$drive`로 지정합니다. 한 달만 만들려면 `--to-month`를 생략합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_status `
  --drive-root "$drive" `
  --from-month 2022-01 `
  --to-month 2025-12
```

월별로 `processed/bike/seoul/rental_status_10min/v1/YYYY-MM.parquet`을 생성합니다. 기존 월이 있으면 중단하므로 이어서 처리할 때는 첫 미완료 월부터 시작합니다. 같은 월을 교체하려는 경우에만 `--overwrite`를 사용합니다. 대시보드를 재시작한 뒤 **서울 → 보유 데이터 → 서울 10분 이용량과 0건 판정 (사후 분석용)** 에서 확인합니다.

당월 대여·반납 집계와 정각 재고, 대여소 기준판이 필요합니다. 게시 다음 날부터 적용되는 기준판의 대여소마다 하루 144칸을 생성합니다. `station_no`와 `bucket_start_kst`가 키이며 한 칸은 시작 시각부터 10분간입니다. 아래 순서로 판정합니다.

| `usage_status` | 조건 | `experiment_rental_count` / `experiment_return_count` |
| --- | --- | --- |
| `observed` | 10분 집계에 행이 있음 | 기록된 대여·반납 건수 |
| `confirmed_zero` | 운영과 수집 근거가 모두 10분 전체를 포함하는 빈 칸 | 0 / 0 |
| `estimated_zero` | 사후 추정 조건을 모두 충족하는 나머지 빈 칸 | 0 / 0 |
| `unknown` | 그 밖의 빈 칸 | NULL / NULL |

- `inventory_pair`와 `net_matches`는 해당 시간의 양쪽 정각에 재고가 있고 재고 변화가 기록된 반납량에서 대여량을 뺀 값과 일치하는지 나타냅니다. 재고 0대도 관측입니다.
- `city_hour_ok`는 한 시간의 여섯 칸에서 서울 전체 대여량과 반납량이 각각 양수이며 앞뒤 4주 같은 요일·시각 중앙값의 10% 이상일 때 참입니다. `station_bracketed`는 같은 대여소의 앞뒤 각각 6시간 안에 거래 기록이 있을 때 참입니다.
- 전월·다음 월의 집계와 다음 달 첫 정각 재고를 경계에서 참조합니다. 인접 월 파일이 없으면 확보된 주만 비교하며 없는 재고나 거래를 만들어 쓰지 않습니다. `processed/bike/seoul/features/`에서 아래 형식의 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`을 찾습니다. 하나라도 없으면 확인된 0건을 생성하지 않습니다. 입력 해시, 누락 파일, 판정 조건과 상태별 건수는 Parquet 메타데이터의 `rental_status`에 남습니다.

이 표는 이후 관측을 사용하므로 예측 시각의 피처로 연결하지 않습니다. 표에서 추정 0건을 제외할 때는 `usage_status IN ('observed', 'confirmed_zero')`로 제한합니다. 기존 10분 집계와 직전·평소 이용량은 그대로 유지합니다. [월별 학습셋 생성](#월별-학습셋-생성)에서 선택한 경우에만 모델 C 정답에 사용합니다.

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

## 지자체 통합 API 계약

Prediction이 10분마다 `POST /api/v1/tenants/{tenantId}/predict`에 한 지자체의 관측 자료를 보냅니다. AI 추론 API v1.0 검토안과 FieldOps v2.4를 기준으로 합니다. 기본 앱 `ai_backend.api.main:app`은 계약 확인용입니다. 모델을 지정하지 않은 이 앱은 유효한 요청에는 관측 지점별로 `predictionAvailable=false`, `rlAvailable=false`, `predictions=null`, `mileage=null`과 빈 센터 목록을 반환합니다. 테스트 예측값을 실제 응답에 넣지 않습니다.

```powershell
uv run --locked uvicorn ai_backend.api.main:app --host 127.0.0.1 --port 8000
```

[로컬 API 문서](http://127.0.0.1:8000/docs)에서 스키마를 조회합니다. 다른 PowerShell 창에서 다음과 같이 [명세 예시](tests/fixtures/prediction_api_v1.json)의 전체 계획 요청을 보낼 수 있습니다.

```powershell
$examples = Get-Content -Raw -Encoding UTF8 tests/fixtures/prediction_api_v1.json | ConvertFrom-Json
$body = $examples.full.request | ConvertTo-Json -Depth 12
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/v1/tenants/001/predict' -ContentType 'application/json' -Body $body
```

- `FULL_PLAN`은 이전 기준을 생략합니다. `TRUCK_TARGETS`는 운행 현황 미수신 센터에도 유효한 `currentPlan`을 요구합니다. 운행 현황과 현재 재고가 실제 0인 경우를 구분합니다.
- [요청 모델](src/ai_backend/api/prediction_input.py)의 `snapshot()`이 관측 지점을 ID 순으로 정렬해 엔진에 넘깁니다. [응답 검사](src/ai_backend/api/prediction_output.py)는 지점별 소속, 누락·중복, 예측 재고 산식과 행동·금액·유효 기간을 대조한 뒤 요청 순서로 돌려줍니다.
- 추론 구현은 `create_app(predict)`에 주입합니다. 함수는 요청 객체를 받아 명세의 JSON 키를 사용하는 사전을 반환합니다. 미지원과 유효한 미지급·`NONE`은 별개입니다. 일시적 장애는 `ServiceUnavailable`로 알립니다. 검증 오류는 400 또는 422, 추론 실패는 500, 일시적 장애는 503입니다.
- [Docker 실행과 장애·배차 검증](docs/rebalancing/api-check.md)에서 서울 전역 요청을 재현할 수 있습니다. 로컬 Prediction 대역이 동일 요청을 한 번 재시도하고 실패·중복 회차를 걸러냅니다. 실제 서비스의 인증·영구 저장·발행과 Java 배차는 별도 통합 검증이 필요합니다.
- 센터의 운행 현황이 없거나 기준 시각보다 10분 이상 오래되면 해당 센터의 마일리지와 트럭 목표를 함께 보류합니다. 가능한 수요 예측과 재고 기준은 계속 반환합니다.

### 서울 FULL_PLAN 로컬 검증

[서울 앱](src/ai_backend/api/seoul.py)을 사용하려면 기본 앱을 종료하고 아래 두 방식 중 하나로 실행합니다. `$drive`는 공유 `bike-ai` 경로입니다. 시작할 때 지정일의 예측 자료를 고정하고, 요청을 받으면 해당 시각의 수요와 요청의 현재 재고로 전망과 기준을 계산합니다. 예측기를 바꾸거나 다른 날짜를 검증하려면 앱을 다시 시작합니다.

**과거 평균으로 시작**할 때는 해당 월의 `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet`만 있으면 됩니다. 지도학습 모델과 월별 학습셋 없이도 전체 계획과 목표 갱신 요청을 처리할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor average
```

[과거 평균 보완 방식](docs/rebalancing/README.md#예측기-선택)은 같은 대여소·10분 칸에서 같은 요일, 평일 또는 주말, 전체 요일 순으로 근거를 찾습니다. 결과의 `forecastVersion`은 `past-avg-v2/적용일/프로필해시`입니다. 전망을 제공한 지점이 없으면 버전은 null입니다.

**모델 C로 시작**할 때는 120분 모델 폴더와 해당 월의 입력이 필요합니다. `--drive-root`에는 공유 루트를 지정하세요. 서울 학습셋은 `training_sets/`와 `regions/seoul/training_sets/`를 지원하며 두 폴더가 모두 있으면 `training_sets/`를 우선합니다. 하루 144회분의 수요를 미리 계산합니다. 기존처럼 `--model-c`만 지정해도 됩니다. 모델 로딩에 실패하면 시작을 중지합니다.

```powershell
$model = Join-Path $drive 'models/horizon-120m-v2/lightgbm/run-20261218-135932-cfbfb477'
uv run --locked --group rl python -m ai_backend.api.seoul --drive-root "$drive" --day 2025-07-02 --tenant-id 001 --predictor model-c --model-c "$model"
```

- 위 주소로 같은 지자체·날짜의 `FULL_PLAN`을 보냅니다. 30·60·120분 값은 기준 시각부터 누적한 대여·반납과 예상 재고입니다. 적정 범위를 산출할 수 있는 지점만 센터 계획에 넣습니다. 08:10에 복구하면 전망은 10:10까지, 재고 기준은 10:00까지 유효합니다.
- 두 예측기 모두 공동 정책을 검증할 때는 `uv run --locked --group rl python`으로 실행하고 명령 끝에 `--policy-f <로컬 F 실행 ID> --validated-centers "data/validated_centers.json"`을 추가합니다. 이때는 대여소 기준판과 수용량 자료도 필요합니다. 매핑 파일은 검증한 대여소 ID와 센터 ID의 문자열 사전입니다. 예를 들어 `{"101":"C01"}`처럼 작성합니다. 두 ID 모두 모델의 학습 슬롯에 있어야 하고 검증일은 F 학습일 이후여야 합니다.
- 지점과 센터가 일치하고 운행 현황·작업 잔량·최근 이용량과 재고 기준이 준비된 곳에만 10분간 마일리지와 트럭 목표를 제공합니다. 권장량은 목표와 현재 재고의 차이로, 차량 배정 전 수량입니다. `rlAvailable=false`인 지점에는 정책을 적용하지 않습니다.
- [전체 계획 계산](src/ai_backend/api/full_plan.py)은 같은 요청·버전·결과에 같은 정책 ID와 센터별 계획 ID를 부여합니다. 등록하지 않은 지자체나 날짜는 미지원으로 반환합니다. 이 앱은 실시간 수요 수집이나 자동 배차를 수행하지 않습니다.

### TRUCK_TARGETS 요청

같은 서울 앱과 URL을 사용합니다. [명세 예시](tests/fixtures/prediction_api_v1.json)의 `targets.request`에서 요청 형식을 확인할 수 있습니다. 예시의 날짜와 ID는 실제 실행 대상에 맞춰야 합니다.

1. Prediction에서 마지막 `FULL_PLAN`의 센터별 `planId`, `validFrom`, `validUntil`과 지점별 `stationId`, `minInventory`, `targetInventory`, `maxInventory`를 저장합니다. 초기 행동과 권장량은 빼고 이 기준만 센터의 `currentPlan`에 넣습니다.
2. 다음 10분 회차에 새 요청 ID·순번·시각, 최신 재고와 이용량, 센터 현황을 보냅니다. 현황이 없으면 `operationsAvailable=false`로 보내고 `currentPlan`은 유지합니다. 차량 0대는 수신된 값입니다.
3. 응답은 30·60분 누적 전망과 10분간의 마일리지, 기존 계획 ID별 최신 목표 전체를 제공합니다. 이전과 같은 목표와 `NONE`도 포함합니다. 예측만 가능한 지점은 센터 목표에서 빠집니다. 잔량 차감과 배차는 FieldOps에서 처리합니다.
4. 갱신 응답으로 저장한 재고 기준을 덮어쓰지 않습니다. 유효한 기준이 없거나 만료되면 `currentPlan` 없이 `FULL_PLAN`을 요청합니다. 예를 들어 08:10 복구 계획은 09:50에 갱신할 수 있고 10:00에는 새 계획이 필요합니다.

## 재배치 실험의 지역 선택

**강화학습**과 **시뮬레이션** 탭은 서울과 대전에서 모두 사용할 수 있습니다. 서울은 정책 E·F, 대전은 마일리지 정책 E를 지원합니다. 지역을 바꾸면 해당 지역의 날짜와 저장 기록을 불러옵니다.

> 아래 설정과 예시는 기존 구현 기준입니다. [①~⑭ 설계](docs/reinforcement/design.md)의 동적 예측, E 5개·F 15개 행동, 반납 후 합산 승인과 대전 F는 다음 판본에서 구현·검증할 항목입니다. 기존 모델을 새 행동표로 해석하지 마세요.

일괄 실험과 최종 시험 CLI에서 `--region seoul`을 생략하면 서울을 사용합니다. 등록되지 않은 지역을 지정하면 실행을 중단합니다. `--drive-root`에는 항상 공유 루트 `bike-ai`를 전달합니다. 서울의 대여소·재고·운행·평소 이용량과 공유 학습셋은 지도학습과 같은 저장 경로 규칙으로 찾습니다.

서울은 기존 `data/rebalancing_*`에 저장합니다. 추가 지역은 `data/regions/<지역 ID>/rebalancing_*` 아래에서 학습 기록, 캐시, 재생, 일괄 실험과 최종 시험 이력을 각각 관리합니다. 지역 정보가 없는 이전 기록은 서울에서만 열립니다. [지역 추가 조건과 검증 범위](RF.md#25번-전-지역-확장-준비)를 참고하세요.

## 서울·대전 정책 학습과 검증 설정

1. **강화학습 → 학습용 수요 예측기**에서 과거 평균을 사용하거나 **120분 모델 C 불러오기**로 해당 지역의 모델을 선택합니다. 모델 C는 0~30분, 30~60분, 60~120분의 대여·반납 모델 6개로 누적 수요를 구합니다. 시민의 선택에 따라 달라지는 당일 실적을 미리 고정할 수 없으므로 고정 가능한 피처만 사용한 모델을 고릅니다.
2. 모델 C로 학습할 때는 지도학습·검증·튜닝에 쓴 마지막 달 **이후**의 날짜와 동일한 피처 조합의 해당 월 학습셋을 준비합니다. 예를 들어 7월까지 사용했으면 8월부터 가능합니다. 재개할 때 저장한 모델 ID와 예측값 해시를 대조합니다. 모델이나 입력이 달라졌다면 새로 학습하세요.
3. **도시 일 예산**과 시민 반응 강도를 고르고 **트럭 조건과 보상 가중치**를 펼칩니다. 모의 센터마다 트럭 1대(설정 범위 1~20대), 속도 20km/h, 자전거 한 대당 작업 시간 30초가 기본입니다. 기본 가중치는 이용 실패 5, 재고 불균형 시간 0.1, 승인 포인트 0.001, 운행 거리 0.2, 우회 시간 0.05입니다. 재개하면 저장한 조건을 복원합니다.
4. **시뮬레이션**에서 서울은 **A~G 검증**, 대전은 **마일리지 검증**을 엽니다. **모델·기록 새로고침** 후 검증일과 예측기, 정책, 배차와 실험 조건을 확인하고 **검증 실행 및 저장**을 누릅니다. 모델 C로 학습한 정책에는 같은 모델을 지정합니다. 비교할 때는 시드·예산·트럭 조건·보상 가중치를 맞추세요.
5. **이 PC의 검증 기록 → 적용률·예산 진단**에서 센터별·10분별로 판단 가능한 대여소 수와 첫 제외 사유를 확인합니다. 적용률은 입력이 갖춰진 대여소·시각의 비율입니다. 10분별 승인액과 잔액, 100P 미만으로 새 제안이 중단된 시각을 따로 봅니다. 이전 기록에 진단이 없으면 새 검증이 필요합니다.

## 대전 타슈 강화학습과 하루 검증

```powershell
uv run --locked --group rl python -m ai_backend.ui.dashboard --drive-root "$drive"
```

1. **대전 → 강화학습**에서 정책 E, 학습일과 목표 단계를 정하고 **새 정책 학습**을 누릅니다. 예를 들어 2026-05-04 하루를 선택하면 144단계가 10분 간격 하루에 해당합니다. 저장 모델에서 이어 학습할 수 있습니다.
2. **시뮬레이션 → 마일리지 검증**에서 학습 종료일 이후의 날짜(예시 2026-05-06)를 고릅니다. **모델·기록 새로고침** 후 B(미지급), C(규칙 지급), E(저장 정책)를 각각 **검증 실행 및 저장**합니다. E는 검증할 체크포인트를 선택하세요. 세 조건 모두 같은 예측기와 10분 규칙 배차를 사용합니다. A는 트럭도 사용하지 않는 별도 기준입니다.
3. **비교·판정**에서 날짜·시민 시드·반응 강도·예산을 맞춘 두 기록을 비교합니다. B와 C, C와 E를 차례로 비교하면 지급 여부와 지급 방식의 영향을 나눠 볼 수 있습니다.

실제 운행 ZIP과 전월 대여소 기준판·내부 ID, 전날의 10분 실적, 적용 월의 평소 이용량 B v2가 필요합니다. 재고는 대여소당 5대, 거치대 10개, 반납 상한 100%, 모의 센터 1곳과 트럭 1대, 기본 도시 일 예산 30,000P를 가정합니다. 자정에 이미 운행 중인 자전거는 따로 셉니다. 결과는 모의 실험이며 실제 재고·지급 실적을 뜻하지 않습니다. 대전 모델 C를 선택하려면 대전용 120분 모델과 같은 피처 조합의 검증 월 자료도 필요합니다. 대전은 F와 A~G 일괄 실험을 지원하지 않습니다.

## 서울 강화학습 관리

**도시 일 예산(P)**은 모든 센터가 공유합니다. 학습과 하루 검증의 기본값은 30,000P입니다. 100P씩 300건을 지급하면 당일 추가 제안이 중단됩니다. [서울 하루 실험](RF.md#26-도시-일-예산-관측과-지급-제어)에서는 첫 10분 안에 소진됐으므로 본 학습 전 예산을 검토하세요. 재개할 때는 저장된 금액을 사용하고, A~G 검증에서는 선택한 정책의 학습 예산과 검증 금액을 대조하세요.

서울에서는 시민이 거치대 수를 넘어 반납할 수 있다고 가정합니다. 적정 재고와 트럭 배치 기준은 기존 거치대 수를 사용합니다. [반납 상한 비교 명령](docs/rebalancing/README.md#시민-반납-상한-비교)으로 네 조건의 실패 건수와 초과 재고를 대조할 수 있습니다.

프로젝트 루트에서 로컬 대시보드를 실행합니다. 아래 명령에 `--drive-root`를 생략하면 **데이터 목록·생성**에서 공유 Drive를 연결할 수 있습니다.

```powershell
uv run --locked --group rl python -m ai_backend.ui.dashboard --drive-root "$drive"
```

1. **서울 → 강화학습**에서 E(마일리지) 또는 F(마일리지와 트럭 개입률)를 고릅니다. 처음에는 서울 자료를 확인한 2025-02-12 하루, 시드 42, 목표 288단계로 시작할 수 있습니다. 선택 기간의 서울 대여소·운행·재고·최근 이용량과 [평소 이용량](docs/rebalancing/README.md#예측기-선택)이 필요합니다.
2. **새 정책 학습**을 누르면 선택일을 모두 준비하고 10분마다 전역 행동을 수집합니다. 하루는 144단계입니다. 학습일은 기간 양 끝을 포함한 날짜 중에서 반복 추출하므로 288단계에 서로 다른 두 날짜가 뽑힌다는 보장은 없습니다. 여러 날을 선택하면 날짜별 입력을 실행 전용 임시 파일에 보관하고 최근 하루만 메모리에 유지합니다. 학습 현황에서 프로세스 메모리, 임시 캐시 크기와 초당 단계 수를 확인하세요.
3. **학습 현황**에서 적용 지점 수, 결측률, 보상과 저장 단계를 봅니다. **저장 후 중단**은 다음 PPO 갱신까지 진행하고 멈춥니다. 기본 288단계마다 저장하며 마지막 구간이 더 짧으면 목표에서 완료합니다.
4. **저장 모델**에서 로컬 실행을 고르고 **재개 후 누적 목표**를 저장 단계보다 크게 지정한 뒤 **이어서 학습**을 누릅니다. [입력 판본과 정책 복원 조건](docs/rebalancing/README.md#정책-저장과-재개)을 적용합니다. 저장 위치는 `data/rebalancing_runs/`입니다.

기본 실행 환경에서도 저장 목록과 상세를 확인할 수 있습니다. 학습에는 선택 그룹 `rl`이 필요합니다. 서울은 모의 센터 6곳을 사용합니다. 기본 과거 평균 예측기는 공휴일을 반영하지 않습니다. 일반 학습·튜닝·워크플로우와 동시에 실행할 수 없습니다. 기존 시뮬레이션 탭의 반납 제안 기능과 E·F 정책 학습은 별도입니다.

대시보드 업데이트 전에 진행 중인 실행은 [E·F 학습 이어가기](docs/rebalancing/README.md#업데이트-전후-정책-학습-이어가기)에서 백업과 기존 코드 판본 복원 순서를 확인하세요.

저장한 E·F를 비교하려면 [서울 A~G 일괄 검증](docs/rebalancing/README.md#서울-ag-일괄-검증)을 실행하세요. 같은 날짜와 시민 시드로 첫 시도 실패율, 지점별 악화, 예산과 주행거리를 비교합니다. 검증 결과는 로컬 `data/rebalancing_experiments/`에 저장됩니다.

## 지역별 시뮬레이션 지도

상단에서 지역을 선택한 뒤 **시뮬레이션**을 엽니다. 탭을 연 채 지역을 바꾸면 재생이 멈추고 선택한 도시의 지도가 표시됩니다. **서울 전체 보기** 또는 **대전 전체 보기**로 해당 도시의 외곽선에 맞춰 돌아갑니다. **지도 전체화면**과 Esc는 두 지역에서 사용할 수 있습니다.

| 지역 | 기본 배경 | 지원 범위 |
| --- | --- | --- |
| 서울 따릉이 | 생활 지도 | 하루 재생, 기간 비교, A~G 검증, 비교·판정 |
| 대전 타슈 | 간략 지도 | 대전 5개 구 지도와 실제 운행 재생, 모의 마일리지 하루 검증·저장 결과 비교. 기간 비교는 미지원 |

하루 재생은 선택한 지역의 대여소 기준판과 운행 자료를 함께 읽습니다. 지역이나 공유 Drive를 바꾸면 진행 중인 하루 재생 요청과 기간 비교 선택이 초기화됩니다. 저장한 하루 검증은 Drive 연결 없이 해당 지역에서 열 수 있습니다. 지역 표시가 없던 기존 기록은 서울에서만 엽니다.

서울의 월별 운행 캐시와 검증 기록은 기존 `data/simulation_cache/`와 `data/rebalancing_replays/`에 둡니다. 추가 지역은 각각 `data/simulation_cache/regions/<지역>/`와 `data/regions/<지역>/rebalancing_replays/`를 사용합니다. 폴더만 만들어도 운행 재생이 활성화되지는 않습니다.

대전의 간략 지도는 인터넷 연결 없이 열립니다. 대전 지역 선택에는 Drive의 `regions/daejeon/` 폴더가 필요합니다. 생활·상세 지도는 온라인 타일을 사용하고 주요 도로 배경은 서울에만 있습니다. 대전 구 경계는 [통계청 2013년 시군구 TopoJSON](https://github.com/southkorea/southkorea-maps/blob/master/kostat/2013/json/skorea_municipalities_topo.json)에서 코드 25010~25050의 5개 구를 추출하고 구 사이의 공통 경계를 제외해 시 외곽선을 만들었습니다. 배경 지도는 위치 안내에만 사용합니다.

## 대전 타슈 하루 재생

**대전 → 시뮬레이션 → 하루 재생**에서 날짜를 고르고 **하루 불러오기**를 누릅니다. 기본일은 실자료로 확인한 2026-05-04입니다. 첫 조회는 해당 월과 자정에 이어지는 이전 운행의 ZIP을 확인하고 로컬에 월별 캐시를 만듭니다. 대여·반납 시각은 실제 기록이고 지도 위 이동은 두 지점을 잇는 직선 추정입니다.

대전의 `regions/daejeon/` 아래에서 `raw/bike/rental_history/`의 ZIP과 `processed/bike/`의 `station_basics`, `station_identity_v1`, `rental_10min`을 읽습니다. 전월 기준판에 좌표가 있는 대여소를 쓰고 번호 재사용으로 내부 ID가 달라진 지점은 제외합니다. 관제·정비·시험용으로 분류한 지점과 연결된 운행은 기존 10분 실적과 같은 기준으로 제외합니다.

다음 명령은 지도 연결 전의 운행을 대여소별 10분 실적과 대조하고 지도에 연결한 운행의 자정 경계 수량을 확인합니다. 자정 실측 재고와 거치대 수는 미확인입니다.

```powershell
uv run --locked python -m ai_backend.rebalancing.adapters.daejeon --drive-root "$drive" --date 2026-05-04
```

## 서울 시뮬레이션 사용법

### A~G 하루 검증과 저장 결과 재생

**이번 버전의 판정은 플랫폼 동작을 확인하는 개발용입니다.** 서울 A~G와 대전 B·C·E의 모의 결과는 최종 정책 성능으로 인용하지 않습니다. 재고 기준, 마일리지 산정, 보상과 성공 판정은 후속 PR에서 설계를 반영한 뒤 같은 입력으로 다시 검증합니다.

1. **서울 → 시뮬레이션 → A~G 검증**을 엽니다. 기본 설정은 2025-07-02, 시민 시드 42, 반응 절편 −1.5, 서울 하루 예산 30,000P입니다. 실행할 때 서울 기준판·수용량·운행·재고·최근 이용량 자료를 확인하세요. A~C에는 [과거 평균 프로필](docs/rebalancing/README.md#예측기-선택)이 필요합니다.
2. **모델·기록 새로고침**으로 모델을 불러옵니다. D~G에는 [고정 가능한 피처](src/ai_backend/rebalancing/evaluation/supervised.py)로 학습한 120분 모델 C와 Drive의 해당 월 학습셋이 필요합니다. E·G는 로컬 정책 E, F는 로컬 정책 F를 선택합니다. 저장 정책을 사용하려면 `uv run --locked --group rl python -m ai_backend.ui.dashboard`로 시작하세요. 모델 C 학습 월, 정책 학습일, 검증일 순서를 확인합니다.
3. 기본 조합은 A(미지급·트럭 없음), B(미지급·규칙 배차), C(과거 평균·규칙 지급), D(모델 C·규칙 지급), E(마일리지 정책), F(공동 정책), G(E와 5분 배차)입니다. 예측기·배차 주기·반응 강도·예산을 바꾸면 **사용자 설정**으로 구분합니다. 예를 들어 F에서 과거 평균을 고르면 모델 C가 없어도 저장한 F 정책을 확인할 수 있습니다. 공동 정책의 배차는 10분으로 고정합니다.
4. **검증 실행 및 저장**으로 선택한 조합 하나를 자정부터 144회 계산합니다. 지도 화면과 독립적으로 서울 전체를 처리합니다. 완료 후 **저장 결과 재생**으로 하루 지도를 열고 시간을 이동합니다. 대여소를 누르면 해당 시각의 모의 재고와 성공한 거래 수를 확인할 수 있습니다. 주황색은 트럭, 파란색은 운행 자전거입니다. 우회·재탐색 구간은 경로 표시에서 확인하세요. 이동 위치는 저장한 좌표 사이의 추정치입니다.
5. 저장 기록은 이 PC에서 Drive와 모델 없이 다시 열 수 있습니다. 기존 **하루 재생**과 **기간 비교**도 계속 사용할 수 있습니다. 검증 화면은 [A~G 일괄 성능 비교](docs/rebalancing/README.md#서울-ag-일괄-검증)와 별도로 한 조건씩 실행합니다.

`data/rebalancing_replays/<실행 ID>/`에 설정과 입력·모델·코드 판본(`manifest.json`), 단계별 사건·시민 반응·차량 동선·지급(`timeline.jsonl.gz`), 하루 지표와 결측 사유(`report.json`)를 저장합니다. 완료 표시와 체크섬을 확인하며 중단된 결과는 목록에 올리지 않습니다. 시간은 한국 시간 자정부터 경과한 초입니다. 모의 결과는 로컬 전용입니다.

### 두 지도 비교와 시연 판정

1. **서울 → 시뮬레이션 → 비교·판정**에서 저장한 기준 실행과 비교 실행을 고르고 **두 지도 비교**를 누릅니다. 날짜·시민 시드·반응 강도·예산·초기 재고·수요가 같은 하루 기록 두 건이 필요합니다. 계산 코드나 예측기가 다른 경우 화면의 경고를 확인하세요.
2. 재생 시각과 지도 위치·배율은 양쪽에 함께 적용됩니다. **대여소**에서 번호를 검색하고 행을 누르면 두 지도의 해당 시점 재고가 열립니다. 우회 경로와 트럭은 표시를 끌 수 있습니다.
3. 지표는 하루 전체의 첫 시도를 집계합니다. 자치구·센터·대여소별로 대여, 반납 또는 합계를 선택하세요. 실패율 개선율은 (기준 실패율 − 비교 실패율) ÷ 기준 실패율입니다. 음수는 악화이며, 기준 실패율이 0이거나 요청이 없으면 산출할 수 없습니다.
4. **시연 판정 · A~G 일괄 결과**에서는 별도로 수행한 [일괄 검증](docs/rebalancing/README.md#서울-ag-일괄-검증)의 실행 ID를 선택합니다. F의 첫 실패 감소, 양방향 실패율, 주행거리, 일 예산, 예측 확보와 악화 지점을 E와 대조합니다. 위의 하루 지도 선택은 판정을 바꾸지 않습니다.

**독립 시험은 한 번만 실행합니다.** 새 일괄 검증에서 `--test-days`로 검증 이후의 미사용 날짜를 예약하세요. 현재 후보 조건은 E·F 정책 학습 각각 14일 이상, 검증 3일 이상, 예약 시험 3일 이상과 F 통과입니다. 이전 형식의 결과는 조회만 가능합니다. 같은 모델 C 경로를 지정하고 다른 PC나 별도 실험에서 사용한 날짜는 `--exclude-dates` 뒤에 공백으로 구분해 입력합니다. 아래 제외일은 예시입니다.

```powershell
uv run --locked --group rl python -m ai_backend.rebalancing.evaluation.holdout --drive-root "$drive" --model-c "$model" --validation "<일괄 검증 ID>" --exclude-dates 2025-07-02
```

최종 시험은 검증 당시의 Drive와 학습셋 경로를 사용합니다. 검증 때 `--datasets`로 지정한 경로는 자동으로 다시 사용합니다. 검증 월과 예약 월의 피처 ID·체크섬, 평소 이용량 파일의 체크섬이 달라지면 시험일을 사용하기 전에 중단합니다. [검증 및 시험 입력 조건](docs/rebalancing/README.md#서울-ag-일괄-검증)을 먼저 확인하세요.

- **날짜 기록**은 기본적으로 OS 사용자 홈의 `.moduta/rebalancing_trials/<지역 ID>/`에 저장됩니다. 같은 계정은 작업 폴더를 옮겨도 같은 기록을 사용합니다. 필요하면 모든 실행 환경에서 `MODUTA_RL_STATE_DIR`에 같은 로컬 절대 경로를 지정하세요. 지정한 경로 아래에 `rebalancing_trials/<지역 ID>/`가 생깁니다.
- **이전 기록**은 현재 작업 폴더의 `data/rebalancing_trials/`에서도 확인합니다. 다른 작업 폴더의 옛 기록이나 다른 PC에서 사용한 날짜는 자동으로 합쳐지지 않으므로 `--exclude-dates`에 포함하세요.
- **시험일 확정**은 첫 시험일의 운행 자료를 읽기 직전에 후보와 모든 시험일을 한 번에 기록하는 시점입니다. 이후 중단해도 재사용할 수 없습니다. 결과는 `data/rebalancing_experiments/`에 저장됩니다. 팀에서 시험 담당 PC와 계정을 정해 실행하세요.

### 기존 서울 재생과 정책 비교

서울 전역 재배치 실험은 [하루 실행과 성능 측정](docs/rebalancing/README.md#하루-실행과-성능-측정) 명령으로 트럭 미사용과 모의 배차를 비교합니다. `--ortools`를 추가하면 [FieldOps 작업량 계획](docs/rebalancing/README.md#fieldops-전체-계획과-부분-갱신)을 바탕으로 [차량별 방문 순서와 이동·상하차](docs/rebalancing/README.md#or-tools-차량-배차와-사건)를 모의합니다. 세부 예제는 [하루 입력과 자전거 수량 검증](docs/rebalancing/README.md#서울-하루-입력과-수량-검증), [예측기 선택](docs/rebalancing/README.md#예측기-선택), [예상 재고와 적정 재고 확인](docs/rebalancing/README.md#예상-재고와-적정-재고)을 참고하세요. 아래 화면은 기존 시뮬레이터를 사용합니다.

[시민 대여·반납 선택과 마일리지 반응](docs/rebalancing/README.md#시민-대여반납-선택과-마일리지-반응)은 Python에서 제안 금액과 우회 거리에 따른 대여소 변경을 모의합니다. 미지급 조건에서도 대여·반납 실패 시 한 번씩 무상 재탐색합니다. [마일리지 승인과 한도](docs/rebalancing/README.md#마일리지-승인과-한도)에서 거래 시점의 승인액을 확인하고 다음 날 실험에 월 누적액을 이어 쓸 수 있습니다.

같은 날의 미지급·트럭 배차·규칙 지급 효과는 [비교 정책과 보상](docs/rebalancing/README.md#비교-정책과-보상)의 `--compare-policies`로 확인합니다. 서울 전체와 센터별로 첫 실패, 재고 이탈 시간, 승인액, 주행거리, 시민 우회 시간을 계산합니다.

[가변 대여소 관측과 공동 행동](docs/rebalancing/README.md#가변-대여소-관측과-공동-행동)은 같은 시각의 서울 전체 대여소를 담당 센터에 연결합니다. 정책 E는 마일리지를, 정책 F는 마일리지와 차량 개입률을 함께 결정합니다. 현재는 Python에서 점수 함수를 연결해 실행할 수 있습니다.

[Gymnasium 환경](docs/rebalancing/README.md#gymnasium-환경)과 [모델 E](docs/rebalancing/README.md#모델-e-학습)·[모델 F](docs/rebalancing/README.md#모델-f-학습)는 Python 3.13에서 `uv run --locked --group rl pytest -q tests/rebalancing/test_gym_env.py tests/rebalancing/test_mileage_training.py tests/rebalancing/test_policy_checkpoints.py tests/rebalancing/test_vehicle_routing.py`로 검사합니다. 기본 대시보드와 웹 배포는 `rl` 그룹 없이 실행합니다. E는 지급 방향을 학습하고 F는 트럭 개입률도 함께 학습합니다. 차량 경로와 실제 배정은 두 모델 모두 FieldOps가 결정합니다.

[정책 저장과 재개](docs/rebalancing/README.md#정책-저장과-재개)는 학습 함수에 `checkpoint`를 지정하면 활성화됩니다. `data/rebalancing_runs/`에 완료한 갱신별로 저장합니다. 현재 이 파일들은 로컬 전용입니다.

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
| rental_history | 매시 02·12·22·32·42·52분 | `seoul/rental_history/수집일/HHmm/대여일_HH.json.gz` 및 `수집일/backfill/대여일_HH.json.gz`, 보완 시 `backfill-1/`·`backfill-2/` |
| weather | 매시 52분 | `weather/{observation,ultra_short_forecast}/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| forecast | 02·05·08·11·14·17·20·23시 22분 | `weather/short_forecast/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| daily | 매일 00:20 | `{seoul,daejeon}/station_info/YYYY-MM-DD.json.gz`, `seoul/hourly_inventory/YYYY-MM-DD/HH00.json.gz` |

- 서울 재고는 [따릉이 실시간 대여정보](https://data.seoul.go.kr/dataList/OA-15493/A/1/datasetView.do), 대전 재고는 [타슈 자체 Open API](https://bikeweb.tashu.or.kr/noticeDetail.do?seq=50)를 사용합니다. 대전 기준정보는 [전국 공영자전거 API](https://www.data.go.kr/data/15126639/openapi.do), 서울 기준정보는 해당 일자의 따릉이 재고 응답에 포함된 대여소 정보입니다. 타슈의 `parking_count`는 대여 가능 대수이며 수용량은 결측으로 둡니다.
- [서울 정각 이력](https://data.seoul.go.kr/dataList/OA-20447/A/1/datasetView.do)은 최근 7개 달력일에서 실행 시점보다 3시간 이상 지난 정각 중 누락된 파일을 수집합니다. 실시간 재고 파일명은 실제 실행 시각을 10분 단위로 내린 값입니다. 관측 지연을 확인할 때 원본 각 페이지의 `collected_at`을 사용합니다. 재고 차이를 실제 대여·반납 이벤트로 처리하지 않습니다.
- **서울 API 전송 보안** — 건별 대여이력은 실시간 재고와 같은 서울시 공식 주소 HTTP 8088을 사용합니다. 별도 포트 설정 없이 예약과 수동 수집이 실행됩니다. 요청 경로의 인증키와 응답 데이터가 네트워크에서 노출되거나 변조될 수 있습니다. 대여이력 수집기는 리다이렉트를 차단하고 요청 URL과 응답 오류 원문을 로그에 남기지 않습니다. 이 조치로 전송 구간이 암호화되지는 않습니다.
- **병합 후 확인** — Actions의 실시간 재고 및 날씨 수집에서 develop 브랜치와 rental_history 항목을 선택해 실행합니다. Drive에서 해당 회차의 세 시간대 파일과 응답 건수를 확인하고, Pages 게시 후 자동 수집 현황과 대조합니다. 응답이 비어 있으면 이후 회차와 전날 보정 결과를 함께 확인합니다.
- [서울 건별 대여이력](https://data.seoul.go.kr/dataList/OA-15182/A/1/datasetView.do)은 기존 `SEOUL_API_KEY`로 `tbCycleRentData`를 대여 시각별로 조회합니다. 대여일 표기는 `YYYYMMDD`, 수집일은 KST `YYYY-MM-DD`입니다. 매 회차 현재와 직전 두 시간을 다시 읽습니다. 04시부터 전날 24시간을 수집하며 같은 날 후속 회차에서 빠진 시간대를 채우고 부분 수집된 시간대를 보완합니다. 보정본도 수신 당시의 잠정치입니다.
- GitHub 예약과 별도로 cron-job.org를 쓰려면 병합 후 기존 `collect-realtime.yml` 호출을 복제해 `2-52/10 * * * *`와 `{"ref":"develop","inputs":{"kind":"rental_history"}}`를 지정합니다. 재고와 다른 실행 그룹에서 처리하고 같은 회차의 기존 파일은 건너뜁니다. 페이지 누락, 응답 오류, 전체 행 검증 실패 시 해당 시간 전체를 최대 두 번 더 조회합니다. 한 회차의 수집 예산은 7분입니다.
- [기상청 실황·예보](https://www.data.go.kr/data/15084084/openapi.do)는 서울·대전 대여소 매핑의 `distinct_needed_cells.csv`에서 확인한 좌표를 [격자 목록](src/ai_backend/collection/grids.csv)에 보관합니다. 두 지역에 같은 좌표가 있으면 한 번만 조회합니다. 발표 후 대기 시간은 실황 40분, 초단기예보 45분, 단기예보 15분입니다. 학습 입력은 예측 당시 수신한 회차를 사용하며, 예보 대상 시각과 발표 시각을 분리합니다.
- 필요한 저장소 Secrets는 `RCLONE_CONFIG`, `SEOUL_API_KEY`, `TASHU_API_KEY`, `DATA_GO_KR_API_KEY`입니다. 기상청 공공데이터포털 서비스와 전국 API는 `DATA_GO_KR_API_KEY`를 사용합니다. 기상청은 53격자 기준 하루 2,968호출(상품·격자당 1페이지, 재시도 제외)을 계획합니다. 서울시 원본은 제공 기관의 HTTP 8088 엔드포인트를 사용합니다.
- 원본 파일은 gzip JSON이며 최상위 `schema_version`, `run_started_at`, `pages`와 각 페이지의 `collected_at`, `response`를 보존합니다. 원격에 존재하는 단위는 건너뛰고 일부 단위가 실패하면 완성된 파일과 `metadata/failures/` 보고서를 게시한 뒤 워크플로우를 실패로 표시합니다. 수집 지연이나 누락은 Actions 이력과 실제 수신 시각으로 확인합니다.

로컬 실행 시 키를 환경 변수에 설정합니다. `--list-keys`로 API 호출 없이 대상 경로를 확인할 수 있습니다. 월별 변환은 원본 폴더와 출력 루트를 각각 지정합니다.

```powershell
uv run --locked python -m ai_backend.collection.realtime inventory --output data/realtime
uv run --locked python -m ai_backend.preprocessing.realtime_month data/realtime daejeon/inventory 2026-12 --output data/realtime_processed
```

재고 Parquet은 대여소·수신 시각별로 원천 ID, 학습용 대여소 번호, 재고 및 좌표를 저장합니다. 원천 관측 시각이 있는 서울 정각 이력에서만 `observed_at`을 채웁니다. 날씨 Parquet은 격자·발표 시각·대상 시각·요소별로 행을 만들고, 강수량 구간 같은 원문 값을 유지합니다. 문화행사·POI는 실시간 수집 범위에서 제외합니다.

### 서울 건별 대여이력 품질 확인

수집기는 대여 시간대별로 정상 거래를 저장합니다. 개별 행의 대여소 번호, 시각, 반납 정보, 이용 시간·거리 등이 잘못되면 그 행만 제외하고 첫 번째 오류 사유를 집계합니다. 정상적인 빈 응답은 0행으로 보관합니다. 응답에 행이 있었지만 전부 잘못된 경우에는 실패로 기록하고 파일을 만들지 않습니다.

- **페이지 조회** — 다음 시작 번호는 필터링 전 행 수로 계산합니다. 매 페이지에서 해당 응답이 밝힌 총건수와 받은 행 수를 대조합니다. 조회 도중 총건수가 늘어도 최초 총건수에 해당하는 마지막 페이지까지만 읽고 그 페이지의 새 행까지 포함합니다. 감소 시 최신 끝에서 멈춥니다. 조회 중 순서가 바뀌거나 범위 밖으로 밀린 거래가 있을 수 있으므로 다음 회차 및 전날 보정본과 함께 확인합니다.
- **중복 처리** — 자전거 ID·대여 시각·대여소 번호가 같으면 한 건을 저장합니다. 뒤쪽 페이지에서 반납이 확인되면 대여 최초 수신 시각을 유지하고 반납 확인 시각은 해당 페이지에서 가져옵니다. 같은 조회에서 반납 시각이나 장소가 충돌하면 대여만 남기고 반납은 미확정으로 둡니다.
- **원본 확인** — 각 페이지의 `response.reported_total`은 API가 알린 총건수, `raw_rows`는 해당 페이지 수신 행 수, `total`은 파일 전체의 저장 거래 수입니다. 첫 페이지의 `response.quality`에는 시간대별 집계가 들어갑니다. 수신 행 수는 저장 거래 수와 오류 제외 행 수, 중복 행 수의 합입니다.
- **실행 보고서** — Drive의 `metadata/runs/rental_history/YYYY-MM-DD/<실행 ID>-<시도>.json`에서 `collection_summary.rental_quality`를 파일별로 확인합니다. `rejected_by_reason`은 고정된 사유별 제외 건수입니다. 마지막 시도에서 전부 무효인 시간대도 검증 결과를 남깁니다. 기존 파일의 거래 행은 신규 저장 행 수에서 제외합니다.
- **자동 수집 현황** — 파일 확보 수와 함께 오류 제외(`invalid_rows`), 중복(`duplicate_rows`), 반납 충돌 거래(`return_conflicts`), 페이지 간 총건수 변경 횟수(`total_changes`)를 확인합니다. 반납 충돌은 중복 통계와 겹칠 수 있습니다. 성공한 회차도 이 수치가 있으면 품질을 확인하세요. 원본 품질을 복구하지 못한 경우 공개 현황에 ‘품질 미확인’ 파일 수를 표시하며 파일 경로는 공개하지 않습니다. 파일 확보 여부만으로 실제 거래의 완전성이나 이용량 0건을 판단할 수 없습니다.

#### 부분 보정본과 보고서 재시도

로컬에서 `--output data/realtime`을 쓰면 대여이력 상태 파일은 기본적으로 `data/realtime.receipts/`에 저장합니다. 상태를 기록할 수 있는지 API 요청 전에 임시 파일로 확인합니다. 권한 오류가 나면 `--receipts data/rental-receipts`처럼 원본 폴더 밖의 쓰기 가능한 경로를 지정하고, 재실행할 때도 같은 경로를 사용하세요.

로컬에서는 상태 폴더의 `.local/`에 출력 루트와 원본 파일의 SHA-256을 반영한 확인 기록을 둡니다. 같은 상대 경로라도 출력 루트나 원본이 달라지면 품질을 다시 확인합니다. 판본 정보가 없는 이전 로컬 기록은 최초 재확인 때 경고가 다시 표시될 수 있습니다. Drive에는 기존 형식의 게시 상태만 올립니다.

**2차 보완 실패를 복원하는 기준**은 최초 보정본이 로컬에 있을 때 1차 부분 보완본을 어떻게 확인했는지에 따라 달라집니다. Drive 목록의 실패 표시만으로 로컬 보완 횟수를 차감하지 않습니다.

| 실패 당시 1차 부분 보완본 확인 방법 | 같은 출력 폴더에 1차 파일을 복사한 뒤의 동작 |
| --- | --- |
| 로컬 파일에서 해시 확인 | 최초 보정본과 1차 보완본의 해시가 모두 같으면 기존 2차 실패를 복원합니다. |
| Drive의 `partial` 표시만 확인 | 최초 보정본 해시와 원격 경로로 기록합니다. 로컬 복사 후에는 파일 해시를 사용하므로 경로로 기록한 실패는 재사용하지 않습니다. 원격 파일은 같은 경로에 덮어쓰지 않는다고 가정합니다. |
| Drive에 `partial` 표시가 없어 `--prior`에서 파일을 읽고 부분 보완본으로 확인 | 이미 1차 해시를 기록했으므로 최초 보정본이 그대로이고 복사한 파일의 해시가 같으면 2차 실패를 복원합니다. 같은 보완 번호를 다시 조회하지 않습니다. |

대여이력 수집이 실패하거나 일부 조회를 미루면 실행 요약보다 실패 보고서를 먼저 저장합니다. 보고서 저장 후 상태 기록 전에 중단돼도 같은 수집일에 다시 실행하면 원본 판본이 일치하는 보고서에서 소진한 보완 횟수를 복원합니다. 미룬 조회는 횟수에서 차감하지 않습니다.

대여이력 수집기가 같은 출력 폴더에서 겹쳐 실행되면 먼저 저장된 원본을 유지합니다. 뒤늦게 완료된 실행은 해당 파일을 건너뛰고 저장하지 않은 응답의 거래 수와 품질 경고를 집계하지 않습니다. POSIX에서는 하드 링크를 지원하는 로컬 파일시스템을 사용하세요.

대여이력 수집 시 `--summary`에는 실행마다 새 파일명을 지정하세요. 예를 들어 첫 실행에 `data/summary-01.json`을 썼다면 같은 회차를 다시 실행할 때는 `data/summary-02.json`을 사용합니다. 이미 보고한 경고는 다음 요약에 중복 집계하지 않으므로 기존 요약을 보존합니다. 지정한 파일이 이미 있으면 API 호출 전에 중단하며, 수집 중 다른 실행이 만든 요약도 덮어쓰지 않습니다.

`--summary`에 지정한 JSON을 저장한 뒤에만 `reported`와 `partial`을 기록합니다. 저장에 실패하거나 요약을 생략했다면 같은 회차를 같은 폴더에서 다시 실행할 때 저장된 원본에서 품질 경고를 복구합니다. 마지막 조회까지 모든 행이 무효인 시간대는 원본이 없어 다음 회차에 새로 조회해야 합니다. 이때 요약 저장이 실패해도 제외 건수는 표준 출력과 별도 실패 보고서에 남깁니다. 요약을 생략해도 실패 보고서에서 재시도 소진이 확인된 보완 요청은 한도에 포함됩니다.

1. **전날 보정** — 저장된 거래 중 오류 행 제외, 반납 충돌, 총건수 변동 중 하나라도 있으면 이후 회차에 해당 대여 시간대를 다시 조회합니다. 단순 중복만 있으면 재조회하지 않습니다. 첫 파일을 보존하고 순서대로 `backfill-1/`, `backfill-2/`에 저장합니다. 정상 결과를 얻으면 멈춥니다. 보완 회차에서 첫 조회와 두 번의 재시도가 모두 실패하면 1회로 셉니다. `SEOUL_API_KEY`가 없거나 공백이면 설정 오류로 보고하고 대기나 횟수 차감 없이 다음 실행에서 같은 번호를 사용합니다. 마감 때문에 시작하지 못했거나 재시도를 끝내지 못한 요청은 차감하지 않습니다. 마지막 조회 도중 마감되거나 HTTP 내부 재시도를 기다릴 시간이 부족한 경우도 포함합니다. 마감으로 중단된 요청은 실패 보고서에 `retry_incomplete: true`로 표시하고 다음 회차에 같은 보완 번호로 다시 조회합니다. 횟수 제한은 원본과 상태 파일이 Drive에 반영된 경우에 적용됩니다.
2. **게시 확인** — Actions는 원본 업로드, 실행 결과 기록, 보고서 게시가 모두 성공한 뒤 `metadata/rental_history/수집일/회차/대여일_HH.*.json`에 실행 보고서에서 확인한 파일별 상태만 남깁니다. 요약이 없으면 상태 파일을 게시하지 않습니다. 일부 수집이 실패해도 보고서에 근거가 있는 항목은 게시합니다. `partial`은 보완 대상, `failed`는 실패한 보완 시도, `reported`는 보고가 끝난 보정본 또는 경고가 있는 최근 파일입니다. 정상 최근 파일은 별도 상태를 남기지 않습니다.
3. **보고서만 누락** — 다음 실행 계획에 같은 원본이 있으면 게시 확인이 없는 파일만 별도로 받아 검증된 품질 건수를 이번 실행에 반영합니다. 보관 원본 다운로드는 재시도를 포함해 60초 후 종료를 요청하고, 응답이 없으면 5초 뒤 강제 종료합니다. 시간 초과나 오류가 발생해도 이미 받은 파일을 검증하고 새 회차 수집을 계속합니다. `quality_restored`에 복구한 경로, `quality_unavailable`에 읽지 못했거나 품질 필드가 없는 경로를 남깁니다. 반납 충돌 건수가 중복 건수를 넘으면 품질 미확인으로 분류하고 해당 통계로 보완 조회를 시작하지 않습니다. 새 조회와 복구 경고가 함께 기록될 수 있습니다. 보고서 게시 뒤 상태 파일만 누락되면 경고가 다시 나타날 수 있으므로 파일별 경로로 대조하세요.
4. **과거 회차** — 최근 세 시간대의 저장 경로는 10분마다 바뀝니다. 이미 계획에서 빠진 회차나 최초 실행 ID의 보고서가 필요하면 Actions의 `collection-reports-…` 보관본에서 실행 ID·날짜·내용을 확인하고 Drive의 원래 보고서 경로에 누락본만 복원합니다. 원본만으로 최초 실행의 시작·종료 시각과 모든 실패 사유를 재구성할 수 없습니다.

### 서울 건별 대여이력 중복 제거와 수신 지연 분석

원본 루트에는 `seoul/rental_history`가 있어야 합니다. 대여 월 기준으로 모으므로 월말 대여분은 다음 달 1일 보정 파일까지 동기화한 후 실행합니다. 아래 경로는 원본을 로컬에 복사한 경우의 예시입니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_history_month data/realtime 2026-12 --output data/realtime_processed
```

- 파일 교체가 중단되면 [중단된 정제 게시 복구](#중단된-정제-게시-복구) 절차에 따라 `uv run --locked python -m ai_backend.preprocessing.publication --inspect data/realtime_processed/seoul/rental_history`로 복구할 파일 두 개를 확인합니다. 확인한 64자리 값을 `$expected`에 담아 `uv run --locked python -m ai_backend.preprocessing.rental_history_month --recover 2026-12 --output data/realtime_processed --expect "$expected"`로 해당 월의 두 결과를 이전 상태로 되돌립니다. 원본을 읽지 않으며 새 결과를 게시하지 않습니다. 미완료 기록이 없으면 `recovered`가 `false`입니다. 다른 달의 게시 기록이 있으면 그 달을 지정하세요. 복구 후 원본 오류를 바로잡고 다시 정제합니다.
- 출력은 `data/realtime_processed/seoul/rental_history/2026-12.parquet`과 `2026-12.delays.json`입니다. 새 스냅샷을 합쳐 다시 만들 때는 전체 원본을 유지하고 `--overwrite`를 붙입니다. 일부 날짜만 있어도 실행되므로 `snapshots`와 `rental_hours`로 입력 범위를 확인합니다.
- 자전거 ID·대여 시각·대여소 번호가 같은 거래는 한 행으로 합칩니다. 확인된 반납을 우선합니다. 여러 파일의 반납 시각이나 장소가 충돌하면 해당 거래의 최초 대여 수신 시각은 보존하고 반납 시각·장소·최초 수신 시각·지연·이용 시간·거리를 비웁니다. 이후 회차가 일치해도 충돌은 유지합니다. 페이지 누락 등 구조 오류는 여전히 게시를 중단합니다. `collected_at`은 선택된 행의 페이지 수신 시각입니다. 성별·생년·사용자 구분은 저장하지 않습니다.
- `rent_first_seen_at`과 `return_first_seen_at`은 해당 정보를 처음 확인한 페이지의 수신 시각(KST)입니다. 예측 시점까지 확인된 이벤트만 각각 사용합니다. 반납 장소·이용 시간·거리는 반납 확인 전에는 사용하지 않습니다. 월초 반납을 집계할 때는 전월 대여분도 읽습니다.
- 지연은 최초 수신 시각에서 실제 대여 또는 반납 시각을 뺀 초 단위 값입니다. 보고서는 대여와 반납별 표본 수, 중앙값, 95백분위수, 600초 이내 수신 건수·비율을 표시합니다. 반납 미확인 건은 `pending_returns`로 따로 세고 반납 지연 계산에서 제외합니다. 수신 지연에는 수집 주기와 누락 영향도 포함됩니다. 10분 이내 수신율만으로 모든 거래의 확보 여부를 판단할 수 없습니다.

월별 `return_conflicts`는 파일 간 충돌이 있는 고유 거래 수이며 `pending_returns`에 포함됩니다. 수집 보고서의 같은 이름은 한 번의 조회 안에서 발생한 충돌 건수입니다. 두 값을 합산하지 않습니다.

#### 서울 대여이력 배포와 롤백 점검

- **배포 순서** — 먼저 월별 변환기가 앞 페이지의 `rent_first_seen_at`을 읽는지, Pages 게시기가 `invalid_rows`·`duplicate_rows`·`return_conflicts`·`total_changes`와 품질 미확인 파일 수 `quality_unavailable`을 모두 보존하는지 확인합니다. 미확인 목록이 비어 있는 실행과 두 파일이 있는 실행을 각각 두 번 게시한 뒤 공개본을 다시 읽어 0과 2로 유지되는지 확인합니다. 목록이 없으면 0으로 채우지 않습니다. 이후 같은 버전의 수집기와 Actions 설정을 적용합니다. 원본 스키마 버전 1만으로는 호환 여부를 알 수 없습니다. 롤백 시에는 새 파일을 읽을 수 있는 변환기와 게시기를 유지하거나 변환과 게시를 일시 중지합니다.
- **수집기 롤백 전** — 수집일(KST)별로 전날 대여 시간대의 `backfill/`·`backfill-1/`·`backfill-2/` 원본과 `partial`·`failed` 상태, 실행 보고서를 대조합니다. 구버전 수집기는 기존 파일이 있으면 건너뛰므로 남은 보완을 이어 가지 않습니다. 보완 대상이 있으면 해당 수집일이 끝나기 전에 호환되는 수집기와 Actions로 보완을 마치거나 해당 수집 작업만 호환 버전으로 유지합니다.
- **수집기 복귀 후** — 중단된 수집일·대여 시간·마지막 보완 번호·실행 ID를 기록합니다. 같은 수집일이면 04시 이후 호환 버전에서 `rental_history`를 다시 실행하고 Drive 원본과 보고서를 대조합니다. 날짜가 바뀌면 자동 계획은 다른 날을 조회합니다. 이때는 당시 수집일의 보완 대상만 별도로 대조하고, 재조회 가능한 시간대는 기존 원본을 보존한 채 누락된 보완본만 복구합니다. 조회 불가 또는 보완 한도 소진은 미복구로 기록합니다. 뒤늦게 확보한 자료의 실제 수신 시각을 과거로 소급하지 않습니다.
- **대여 지연 복구** — 구버전 변환기가 뒤 페이지의 반납 수신 시각을 최초 대여 수신 시각으로 사용했을 수 있습니다. 해당 월의 기존 출력 두 개를 백업하고 다음 달 1일 보완본까지 포함한 전체 원본으로 위 변환 명령을 새 출력 폴더에서 실행합니다. 중복 거래의 최초 수신 시각, 스냅샷 수, 지연 표본을 대조한 뒤 기존 출력 경로에 `--overwrite`로 재생성합니다. `--recover`는 중단된 게시에만 사용합니다.
- **Pages 경고 복구** — `collection-status-data`의 현재 커밋을 보관합니다. 별도 작업 사본에서 게시 워크플로우와 같은 Drive 조회 환경으로 `python -m ai_backend.collection.publish_status --archive <사본의 status 경로> --date YYYY-MM-DD`를 실행합니다. 네 품질 지표만 있고 `quality_unavailable`이 없는 실행은 Drive 보고서를 재조회해 누락된 건수만 채웁니다. 보고서에 값이 없으면 기존 지표를 유지하고 미확인 건수는 비워 둡니다.
- **복구 검증** — 네 지표까지 사라진 구버전 이력은 Drive 보고서가 온전한 실행 ID만 사본의 `status/YYYY-MM-DD.json`의 `rental_runs`에서 제외한 뒤 위 명령을 다시 실행합니다. 자정 경계라면 다음 날도 순서대로 재게시해 `rental_carryover`를 대조합니다. 실행 ID가 모두 유지되고 네 지표와 `quality_unavailable`이 Drive 보고서와 일치하는지 확인합니다. 이 값은 원본 목록 길이와 같은 0 이상의 정수여야 하며 경로·거래 정보는 공개하지 않습니다. 오늘·어제도 함께 갱신되므로 검증한 날짜만 최신 이력에 반영하고 Pages를 다시 게시합니다.

### 수집 실행 이력과 일일 재고 누락 확인

- 각 실행의 보고서는 `metadata/runs/<종류>/<시작일 KST>/<Actions 실행 ID>-<시도 번호>.json`에 보관합니다. 실행 예정·시작·종료 시각, 시작 지연(초), Drive 조회·수집·원본 업로드·일일 검사 결과와 수집 요약(계획·저장·건너뜀·실패)을 기록합니다. 원본 업로드 결과와 보고서 게시 단계는 Actions에서 각각 확인할 수 있습니다. Drive 게시 실패 시 작업 화면의 `collection-reports-…` 아티팩트에서 보고서를 30일 동안 확인할 수 있습니다.
- 예약 이벤트에 정확한 회차 시각이 있으면 그대로 사용합니다. cron만 전달되면 GitHub 실행 생성 시각 이전의 가장 가까운 예정 시각을 추정하고 `scheduled_at_source=estimated_from_run_created_at`으로 표시합니다. 이벤트 생성 자체가 한 주기 이상 늦으면 실제 예약 회차와 다를 수 있습니다. 수동 실행의 예정 시각·지연은 null입니다. 실행 시작은 러너의 첫 단계, 종료는 수집·원본 업로드·일일 검사 후 보고서를 작성하는 시점입니다.
- 일일 작업은 전날(KST) 서울과 대전의 00:00~23:50 재고 파일을 각각 144개와 대조합니다. `metadata/inventory_coverage/YYYY-MM-DD/<실행 ID>-<시도 번호>.json`에서 지역별 보유·누락 개수와 누락 구간 시작 시각을 확인합니다. 예를 들어 07:03 예정 작업이 07:14에 수집을 시작해 07:10 파일만 남겼다면 07:00은 누락입니다. 이는 파일 존재 기준이며, 대여소마다 원천에서 측정한 시각이나 누락 원인은 원본·실행 기록과 함께 확인합니다. Drive 조회 실패는 검사 실패로 기록하고 누락 개수를 확정하지 않습니다.

대시보드의 **자동 수집 현황**은 [GitHub Pages 날짜별 JSON](https://moduta.github.io/ai-backend/status/YYYY-MM-DD.json)에서 서울·대전 현황을 함께 읽습니다. URL의 `YYYY-MM-DD`를 KST 날짜로 바꾸세요. 팀원은 로그인이나 실시간 Drive 경로 설정 없이 날짜와 지역 카드를 선택할 수 있습니다. 확보 회차는 표시된 점검 시각까지 Drive에서 확인된 10분 단위 파일입니다. 같은 이름의 폴더는 ID별로 조회하고 같은 회차를 한 번만 셉니다. 게시 전 날짜와 네트워크 오류는 별도로 표시합니다. GitHub 예약과 외부·수동 호출 모두 최근 실행에 포함합니다.

**운영 설정** — 저장소의 Settings → Pages → Build and deployment → Source에서 **GitHub Actions**를 한 번 선택합니다. `develop`에 게시 워크플로우가 반영되면 **수집 현황 Pages 게시**를 수동 실행해 첫 배포를 확인할 수 있습니다. 이후 수집 또는 복구 워크플로우가 종료될 때마다 KST 오늘·어제의 현황을 대조합니다. 특정 과거 날짜를 게시하거나 재집계할 때는 수동 실행의 `date`에 날짜를 입력합니다. 이전 날짜의 요약은 전용 `collection-status-data` 브랜치에 보존하고, 기존 홈페이지·개인정보처리방침·이용약관과 날짜별 JSON을 함께 배포합니다. 게시 작업이 실패하면 이전 배포와 점검 시각이 유지됩니다. 개별 기상 파일 조회만 실패하면 해당 실행은 미확인으로 게시합니다. 공개 항목은 지역별 확보 시각, 실행 ID·시각·방식, 수집·업로드 결과와 건수, 기상 대조 건수입니다.

**서울 건별 대여·반납**은 수집 시작 시각을 10분 단위로 내린 회차별로 최근 세 시간대의 파일 확보 여부를 보여줍니다. 실행 이력은 작업 시작일에 남고, 자정을 넘겨 수집을 시작한 경우 회차와 신규 행은 실제 수집일에만 집계합니다. 실행 시간 제한으로 미시도 파일이 남으면 신규 저장 또는 기존 파일이 있는 경우 부분 성공, 모두 미확보이면 실패로 표시합니다. 신규 행 수에는 반복 조회가 포함됩니다. 업로드 보고서를 기준으로 하며, 거래 행이나 자전거 ID는 Pages에 공개하지 않습니다. 전날 보정 진행률은 기본 보정본이나 보완본이 있는 대여 시간대를 한 번씩 셉니다. 추가 조회가 실패하거나 미뤄져도 이미 확보한 시간대는 유지하며, 보정 행 수에는 이번에 새로 저장한 행만 더합니다. 전날 보정은 늦게 공개된 거래를 보완하지만 빠진 과거 회차의 최초 수신 시각은 복원할 수 없습니다.

**대여이력 보고서 장애와 롤백** — 대여이력 목록 조회·복사에 실패하거나 날짜당 120초를 넘기면 이전 공개 기록을 유지하고 해당 항목에 조회 미확인을 표시합니다. 재고·날씨 현황은 계속 갱신합니다. 다음 게시에서 다시 대조합니다.

이전 게시기로 롤백하면 다시 쓴 날짜에서 `rental_runs`가 사라질 수 있습니다. 롤백 전 `collection-status-data`의 커밋을 기록하고 Drive의 `metadata/runs/rental_history/` 보고서를 보존하세요. 새 게시기로 돌아온 뒤 **수집 현황 Pages 게시**를 실행합니다. 오늘·어제 외에 롤백 기간에 다시 게시한 날짜도 `date`로 각각 지정하고 해당 날짜 JSON의 `rental_available`과 `rental_runs`를 확인합니다. Drive 보고서가 없으면 기존 커밋의 날짜별 JSON에서 해당 기록을 대조해 복원합니다.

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
