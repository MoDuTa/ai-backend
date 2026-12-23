# 대전 정답 정책과 모델 학습

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[대전 빠른 시작](QUICKSTART.md) · [정제 명령](preprocessing-cli.md) · [결과 저장 위치](../storage.md#학습-결과의-지역별-저장-위치)

공통 학습셋에서 학습 시점에 선택할 수 있는 정답 정책은 [공통 학습셋 명세](../unified-training-dataset.md)를 확인하세요.

## 대전 정답 생성 정책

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

## 대전 워크플로우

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

내부 ID 판본과 60분 기준 정답이 있어 자동 선택 중 증강 가능 여부를 확인할 때나 증강 방식으로 재개할 때는 10분 실적의 `manifest.json`에 같은 Drive 안의 링크도 허용하지 않습니다. 연결 경로 오류가 나면 [10분 실적 명세 복구 방법](../storage-layout.md#연결-경로와-조회-실패)을 확인하세요. 별도의 보정 명세 `station_rekey_v1/manifest.json`은 같은 Drive 안의 유효한 명세 파일을 가리킬 수 있습니다.

사전 생성본의 최상위 명세는 새 월이 뒤에 추가될 때 전체 체크섬이 달라질 수 있습니다. 새 학습셋에는 `target_receipt_scope`로 기존 마지막 월과 해당 월에 적용한 기준의 해시를 남깁니다. 재개할 때는 시작 월이 같고 종료 월이 늘었으며 기존 월의 정답 항목, 생성 기준, 해당 월과 다음 달 첫 110분 중 같은 분할에 적용되는 공백이 같아야 합니다. 범위 기록이 없는 구버전 학습셋은 최상위 명세까지 원래 체크섬이 일치해야 재사용합니다.

재개할 때는 최초 실행의 내부 ID 설정과 입력 판본을 확인합니다. 모델 저장 후 게시가 중단된 동안 내부 ID를 새로 도입했다면 기존 실행을 그대로 재개하지 못할 수 있습니다. 기존 실행을 보존하고 변경된 입력으로 새 실행을 시작하세요.

## 대전 학습 탭

지역을 **대전**으로 바꾸고 **학습** 탭에서 로컬 또는 공유 Drive의 피처 조합과 학습·검증 월을 선택합니다. 네 알고리즘의 기본 설정, 사용자 정의 설정과 Optuna 자동 튜닝을 지원합니다. 대전도 최대 예측 시간에 따라 2·4·6개 모델을 학습합니다. 120분은 0~30분, 30~60분, 60~120분에 대여와 반납을 하나씩 학습합니다. 서울의 정각 재고 검증은 대전에 적용하지 않습니다.

같은 탭을 새로고침하면 저장한 지역에서 여전히 사용 가능한 피처 조합과 학습·검증 월을 복원합니다. 사용자가 직접 지역을 전환하면 피처·월·설정과 제목·설명을 초기화합니다. 실행 중에는 시작한 지역의 모델 경로, 진행 표시와 실패 이력을 유지합니다.

## 대전 모델 C 학습 CLI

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

## 대전 모델 재검증과 독립 테스트

상단에서 **대전 → 성능 검증**을 선택합니다. 로컬과 공유 Drive에 저장된 대전 모델을 실행자별로 찾고, 모델을 선택한 뒤 같은 피처 조합의 학습셋 위치와 평가 종류를 지정합니다.

| 평가 종류 | 선택 가능 기간 | 용도 |
| --- | --- | --- |
| 일반 재검증 | 2025년 7~12월 | 기존 검증 결과를 다시 확인하거나 검증 기간을 바꿔 비교 |
| 독립 테스트 | 2026년 1~6월 | 학습과 모델 선택을 마친 뒤 성능 확인 |

시작 월부터 종료 월까지 모든 달의 학습셋이 필요합니다. 2026년 7월 이후는 예비 기간으로 제외합니다. 대전은 모델과 같은 정답 정책으로 대여·반납 오차를 계산하며 재고 비교는 서울에서만 표시합니다. 검증 실행마다 별도 평가 ID를 발급해 원본 모델과 연결하고 로컬 MLflow에 평가 지역과 사용한 데이터 버전을 남깁니다. 공유 가능한 평가 결과는 연결한 Drive의 `regions/daejeon/models/evaluations/<모델 식별자>/`에 게시합니다.

## 대전 달력·기상·이용량 학습 피처 선택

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

## 대전 고도 및 SD·OD·DC 학습 피처 선택

DC 이력과 전월 이용량은 그달 말까지 12시간을 채운 도시 대여 공백만 제외합니다. 일반 집계와 내부 ID 재집계 모두 판정표와 시간별 명세의 `month_end_gaps`에 적용 구간을 남깁니다. 이전 집계에서 다음 달에야 확정된 공백이 발견되면 해당 월의 10분 판정표와 시간별 집계를 다시 생성한 뒤 DC 매핑을 갱신하세요.

1. 대전 월별 생성 코드가 있는 버전으로 대시보드를 시작하고 **데이터 목록·생성 → 지역 → 대전 → 생성할 월**을 선택합니다. 전월 타슈 대여소 기준정보와 해당 월의 기록 기반 모델 C 정답이 필요합니다.
2. **사용 가능 입력**에서 필요한 항목을 체크하고 **월별 데이터셋 생성**을 누릅니다. 예를 들어 고도와 SD·OD·DC를 선택하면 고도 1열과 이웃 묶음별 직전 10·30·60분 대여·반납 합계 6열씩 총 19열이 추가됩니다.
3. **보유 데이터 → 학습**에서 결과와 결측률을 확인합니다. 출력은 예측 시간별로 분리합니다. 120분은 `data/training_sets/horizon-120m-v2/regions/daejeon/`, 기본 60분은 `data/training_sets/regions/daejeon/` 아래에 조합별로 저장합니다. 내부 ID v1 적용 시 정답 A에서 고도와 이웃 3종만 선택하면 `features-srtm_elevation-sd-od-dc-id_v1/YYYY-MM/`, 기본 입력은 `features-base-id_v1/YYYY-MM/`입니다. 긴 조합은 Windows 경로 길이를 줄이기 위해 `features-dj1-…`로 저장합니다. 실제 피처 ID는 `manifest.json`의 `feature_groups`에서 확인합니다. 팀원도 같은 [월별 처리 코드](../../src/ai_backend/features/daejeon_monthly.py)와 대전 등록 설정이 필요합니다.

대전 공유 폴더 `regions/daejeon/processed/bike/` 아래의 `station_identity_v1/` 및 `station_rekey_v1/`을 함께 사용합니다. 전월 기준판의 `model_station_id`를 학습 범주로 넣고 원본 `station_no`는 시각과 함께 정답을 연결할 때 사용합니다. 보정본 manifest에 있는 월·자료는 보정본으로 읽고 그 외에는 기존 자료를 읽습니다. 두 폴더가 모두 없는 이전 환경에서는 원본 번호를 사용합니다. 기존 학습셋은 유지되므로 새 ID를 적용하려면 월별 학습셋을 다시 생성합니다.

[내부 ID 재정제 모듈](../../src/ai_backend/preprocessing/daejeon_rekey.py)은 2022-08~2026-10 기준판에서 2025년 3~4월의 번호 변경을 처리합니다. 월별 학습셋을 만들 때는 재실행할 필요가 없습니다. 재현하려면 `$hourlyTrain`과 `$hourlyLater`에 DC용 시간 집계 폴더 두 곳을 지정하고 작업·출력에는 새 로컬 경로를 사용합니다.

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
