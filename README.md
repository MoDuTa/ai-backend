# MoDuTa AI Backend

모두타의 예측·재배치 지원 AI 서비스입니다

## 폴더 구조

```text
ai-backend/
├─ src/ai_backend/
│  ├─ preprocessing/    # 원본 데이터 정제 및 대여소별 10분 실적 집계
│  ├─ features/         # 평균 이용량 계산 및 학습 입력 생성
│  │  ├─ dataset_catalog.py       # 수록 기간과 실제 한 행 조회
│  │  ├─ monthly_inputs.py        # 월별 필수 입력과 선택 피처 탐색
│  │  ├─ monthly_context.py       # 교통·행사 피처 집계
│  │  └─ build_monthly_dataset.py # 월별 피처·정답 파일 생성
│  ├─ training/         # 정답 생성, 학습 및 평가
│  │  ├─ build_targets.py         # 두 30분 구간의 대여·반납 정답 생성
│  │  ├─ model_c_data.py         # 월별 피처·정답 결합과 범주 인코딩
│  │  ├─ model_c_metrics.py      # 대여·반납량 및 실측 재고 검증
│  │  └─ train_model_c.py        # 모델 C 학습·검증과 파일 저장
│  ├─ prediction/       # 최신 입력 조회, 모델 추론 및 결과 저장
│  ├─ flows/            # Prefect 워크플로와 실행 주기
│  ├─ ui/               # NiceGUI 학습 관리 화면
│  │  ├─ dashboard.py   # 데이터·학습 탭, 작업 진행, 모델 비교
│  │  ├─ model_c_results.py # 실시간 학습 진행과 저장된 검증 결과
│  │  └─ data_workspace.py # Drive 목록, 예시 행, 월별 데이터셋 생성
│  └─ api/              # FastAPI 예측 결과 조회
├─ scripts/             # 수동 실행 스크립트와 스모크 테스트
├─ tests/               # 자동화 테스트
├─ data/                # 로컬 데이터 작업 폴더, Git 제외
└─ pyproject.toml       # Python 프로젝트와 의존성 설정
```

정제부터 운영까지 아래 순서로 구현합니다.

1. `preprocessing/`에서 대여·반납 실적, 정각 실측 재고, 교통 승하차 및 문화행사 자료를 정리합니다.
2. `features/`에서 0건과 결측을 구분하고 예측 기준 시각 이전 기록으로 평균 대여·반납량을 계산합니다. 월별 학습셋 생성에서는 달력·공휴일, 날씨, 주변 교통·행사 정보를 선택해 대여소와 기준 시각에 연결합니다.
3. `training/`에서 모델 C의 0~30분과 30~60분 대여량·반납량 정답으로 LightGBM 회귀 모델 4개를 학습합니다. 현재 재고에 예상 반납량을 더하고 예상 대여량을 빼서 재고를 계산합니다. 정각에서 시작한 60분 예측은 다음 정각 실측 재고가 있는 경우 평가합니다.
4. `prediction/`에서 최신 입력으로 예측하고 결과를 저장합니다. `flows/`에서 정제·학습 실행과 10분 예측 주기를 관리하고, `api/`에서 저장된 결과를 제공합니다.

### 학습 관리 화면

프로젝트 루트에서 실행한 뒤 [로컬 학습 관리 화면](http://127.0.0.1:8080)을 엽니다. 다른 포트는 `--port 8081`처럼 지정합니다.

```powershell
uv run --locked python -m ai_backend.ui.dashboard
```

**데이터 목록·생성** 탭에서 공유 Drive의 `bike-ai` 폴더를 지정합니다. 시작 경로는 `--drive-root`나 `MODUTA_DRIVE_ROOT`로 지정할 수도 있습니다. 화면에서 연결한 경로는 같은 브라우저에 저장합니다. 시작 시와 **목록 새로고침**을 누를 때 등록된 경로 패턴을 다시 탐색합니다. 원본·정제·학습 파일의 수록 기간, 설명과 실제 한 행은 **보유 데이터**에서 확인할 수 있습니다.

월을 고르면 그 월에 사용할 수 있는 입력과 입력별 파일명·생성되는 피처 컬럼·한국어 의미를 표시합니다. 대여소 기준판과 월별 10분 대여·반납 집계는 필수이며, 공휴일 원본과 정제된 날씨·강수형태·버스·지하철·행사는 선택할 수 있습니다. 대여이력 ZIP처럼 전처리가 필요한 원본은 보유 목록에서 조회할 수 있습니다. 새 데이터 유형은 파일 경로와 생성 때 적용할 처리 규칙을 등록합니다.

**월별 데이터셋 생성**을 누르면 입력 확인, 피처 생성, 정답 생성, 파일 저장 단계가 표시됩니다. 완료 시 행 수와 저장 경로를 확인할 수 있습니다. 결과는 `data/training_sets/features-<조합>/YYYY-MM/` 아래의 `features.parquet`, `targets.parquet`, `manifest.json`으로 저장합니다. 같은 월도 조합별로 보관하며, 같은 조합의 기존 결과는 보호합니다. 출력 루트를 바꾸려면 `--output-dir`를 지정합니다. CLI에서는 `uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "<경로>" --month 2024-05 --features weather subway events`로 실행합니다.

`--features` 없이 CLI를 실행하면 기존 기본 피처와 기존 월별 경로를 사용합니다. `--features`만 넣으면 필수 입력과 기본 달력 피처로 생성합니다.

대여소 기준판은 기준월 시작일과 게시 다음 날 중 늦은 날부터 사용합니다. 시간별 실황은 1시간 뒤부터 입력으로 사용합니다. 교통 피처는 선택한 월 시작 직전 56일의 같은 요일·시간대 평균입니다. 행사 피처는 행사일이 확인된 주변 일정의 당일 개수를 집계합니다. 일정 보관본은 당시 공개 시점 이력이 없어, 행사 피처를 사용한 평가에는 그 제약이 있습니다.

월별 정답은 연속된 10분 구간 세 칸을 합산합니다. 공유 Drive의 `processed/bike/seoul/features/`에 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`이 모두 있으면 [운영·수집 구간](#10분-이용량과-학습-정답)과 10분 집계 월 파일을 사용합니다. 두 근거로 확인된 빈 구간은 0건으로 채우고 미확인 구간은 결측으로 둡니다. 근거 파일이 빠져 있으면 집계에 실제로 기록된 구간만 사용합니다. 다음 달 집계 파일이 있으면 말일의 정답을 만들 때 다음 달 첫 50분까지 확인합니다. 기존 월별 학습셋을 다시 만들려면 다른 출력 폴더를 지정합니다.

**학습** 탭에서 같은 피처 조합의 학습 월과 검증 시작·종료 월을 고르고 **전체 실행**을 누릅니다. 선택한 학습 월은 검증 시작보다 앞서야 하고, 검증 기간에 해당하는 모든 월의 학습셋이 필요합니다. `train_model_c.py`는 피처와 정답을 대여소·시각 키로 결합합니다. 검증 기간의 거래를 학습 정답에 섞지 않도록 경계를 넘는 정답은 제외하고, 각 모델의 결측 정답을 따로 제외합니다.

같은 실행에서 사용하는 모든 학습·검증 월의 `manifest.json`에 같은 `target_basis`가 있어야 합니다. 기준이 다르거나 확인할 수 없으면 해당 월을 표시하고 실행을 중단합니다. 결과 모델의 manifest에도 사용한 정답 기준을 저장합니다.

실행마다 `data/models/model_c/run-*/`에 LightGBM 모델 4개, 피처 순서와 범주 인코딩의 `manifest.json`, 월별·전체 MAE의 `metrics.json`을 저장합니다. `--models-dir`로 저장 위치를 변경할 수 있습니다. **모델 비교**에서는 저장된 실행을 선택해 30분·60분 누적 대여·반납 MAE와 표본 수를 확인합니다. 연결한 데이터 폴더에 정각 재고가 있을 때는 시작·종료 재고가 모두 관측된 60분 예측을 평가합니다. 두 구간을 각각 학습한 모델의 MAE는 실행별 **구간별 모델 MAE**에서 확인할 수 있습니다.

모델 비교의 실행 목록에는 저장된 정답 기준을 함께 표시합니다. 여러 실행을 고른 경우 기준이 다르거나 미기록인 실행이 있으면 평가 표본을 확인하라는 안내가 표시됩니다.

CLI에서도 같은 기능을 실행할 수 있습니다. 예를 들어 기본 피처 조합의 2024년 1월로 학습하고 2월을 검증하려면 아래 명령을 실행합니다. 정각 재고 평가에는 `--inventory-dir`로 월별 재고 Parquet 폴더를 추가합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02
```

### 데이터 정제 스크립트

아래 입출력 경로는 공유 Google Drive의 `bike-ai/`를 기준으로 합니다. 각 스크립트는 프로젝트 루트에서 `uv run python -m ai_backend.preprocessing.<모듈명> --help`로 실행 옵션을 확인할 수 있습니다. 로컬 처리에는 Git에서 제외되는 `data/`를 사용할 수 있습니다.

| 모듈 | 입력과 처리 | 출력 경로 |
| --- | --- | --- |
| `rental_10min` | `raw/bike/seoul/rental_history/`의 ZIP·CSV에서 대여와 반납을 발생 대여소·시각별로 집계합니다. `--january`로 전년 12월 대여분의 1월 반납을 반영할 수 있습니다. | `processed/bike/seoul/rental_10min/YYYY-MM.parquet` |
| `inventory_hourly` | `raw/bike/seoul/inventory_hourly/`의 ZIP·CSV에서 정각 실측 재고를 읽습니다. | `processed/bike/seoul/inventory/YYYY-MM.parquet` |
| `station_transit_map` | 대여소 좌표와 `raw/transit/seoul/`의 버스 정류장·지하철역 위치 기준판을 반경으로 연결합니다. | `processed/bike/seoul/features/station_transit_map/YYYY.parquet` |
| `transit_ridership_hourly` | `raw/transit/seoul/`에서 정류장·역별 시간 승하차를 정리합니다. 거리 매핑을 지정하면 대여소 주변 승하차도 합산합니다. | `processed/bike/seoul/features/transit_hourly/YYYY.parquet`, `station_transit_hourly/YYYY.parquet` |
| `station_event_map` | `raw/event/seoul/history/`의 문화행사 CSV와 대여소 좌표에서 행사 일정과 거리 매핑을 만듭니다. | `processed/bike/seoul/features/station_events/YYYY/`의 `event_schedule.parquet`, `station_event_venues.parquet` |

교통 승하차 집계 반경은 매핑을 만들 때 지정한 후보 반경 이내여야 합니다. 후보 반경을 기록하지 않은 기존 매핑에서 집계 반경이 확인 가능한 최대 링크 거리를 넘으면 해당 연도 매핑을 다시 생성합니다. 정류장·역 실적과 대여소 주변 집계를 함께 게시하다 중단되면 같은 `--station-map`을 지정해 재실행합니다. 두 파일의 게시가 끝날 때까지 학습셋 생성은 해당 연도의 주변 집계를 사용 가능한 입력으로 표시하지 않습니다.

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

팀 공용 학습셋 경로는 GUI의 `--output-dir`로 지정할 수 있습니다. 교통 자료의 제공 범위와 누락 기간은 Drive의 `raw/transit/seoul/metadata/`에서 확인합니다.

## 협업과 검증

이 변경의 기준은 [공통 협업 규칙 개정본](https://github.com/MoDuTa/.github/blob/0f73a1af1716771f4b8ea62055ce777ae361db1b/CONTRIBUTING.md)입니다

- 작업 브랜치 예시: `feat/rental`, `fix/12-return-status`. WBS 번호는 필수가 아닙니다
- PR 제목 예시: `feat: 대여 기능 추가`, `fix(auth): 만료 처리 수정`
- 작업 중 커밋 메시지는 강제 검사하지 않으며, Squash 최종 커밋에는 PR 제목을 사용합니다
- 이슈는 PR 본문에서 연결하고, WBS·Jira 링크는 필요한 경우 참고 정보로 적습니다

### 규칙 전환 순서

[공통 규칙 PR #1](https://github.com/MoDuTa/.github/pull/1)을 먼저 승인·머지한 다음 이 저장소의 전환 PR을 반영합니다

공통 문서가 아직 머지되지 않은 검토 단계에서도 위 개정본을 기준으로 합니다. 기존 공통 문서의 WBS 필수·대괄호 PR 제목·중간 커밋 형식 강제 안내 대신, 이 절의 새 규칙을 적용합니다. 전환 PR이 반영되지 않은 다른 브랜치의 검사는 자동으로 바뀌지 않습니다
