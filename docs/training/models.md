# 모델 C 학습과 중단 복구

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[월별 학습셋](datasets.md) · [튜닝과 워크플로우](workflows.md) · [모델 평가](evaluation.md) · [저장 위치](../storage.md#학습-결과의-지역별-저장-위치)

로컬 **학습** 탭에서 모델 C를 학습합니다. 상단 **최대 예측 시간**은 월별 생성과 학습에 함께 적용됩니다. 워크플로우와 원격 학습 요청은 각각 별도로 선택합니다. 세 화면 모두 처음에는 **120분 · 모델 6개**가 선택됩니다. 기존 60분 학습셋을 쓰려면 **60분 · 모델 4개**로 전환하세요.

`train_model_c` CLI는 `--max-minutes`를 생략하면 **60분 · 모델 4개**로 실행합니다. 웹 기본값과 맞추려면 120분 학습셋을 준비하고 `--max-minutes 120`을 지정하세요.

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

## 120분 학습과 재개 예시

서울에서 같은 피처 조합의 2024년 5월·6월을 120분으로 생성한 경우입니다. 학습·튜닝 CLI의 `--dataset-dir`에는 `features-*`의 바로 위 폴더를 지정합니다. 월별 생성·Prefect CLI에서는 학습셋 루트를 지정하면 시간별 하위 경로가 자동으로 붙습니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --dataset-dir data/training_sets/horizon-120m-v2 --profile features-base --train-months 2024-05 --validation-start 2024-06 --validation-end 2024-06 --max-minutes 120 --resume
```

## 학습 화면 사용 순서

1. **학습셋 위치**와 **피처 조합**을 고릅니다. 팀원이 공유한 학습셋은 같은 Drive를 연결하고 **학습셋 새로고침**을 누르면 나타납니다.
2. 연도별로 학습 월을 고르고 검증 시작·종료 월을 지정합니다. 연도를 바꿔도 선택한 월은 유지됩니다. 학습 월은 검증 시작보다 앞서야 하고 검증 구간의 모든 월에 학습셋이 있어야 합니다.
3. **LightGBM**, **XGBoost**, **CatBoost**, **Random Forest** 중 하나를 고릅니다. **기본 설정**에서 적용값을 확인하거나 **사용자 정의**에서 손실함수와 알고리즘별 설정을 바꿉니다. 예를 들어 CatBoost의 Huber 손실을 고르면 경계값 `delta`가 나타납니다. 알고리즘을 오가도 같은 화면에서 입력한 값이 유지됩니다. **기본값으로 초기화**는 선택한 알고리즘에만 적용됩니다.
4. **검증 기준 → 모델 선택 지표**에서 MAE(기본값)·MSE·RMSE 중 하나를 고릅니다. 예를 들어 학습 손실함수를 Poisson으로 설정하고 검증 MSE로 모델을 비교할 수 있습니다.
5. **실행 요약 → 실행 제목**에 실험 이름을 입력합니다(선택, 최대 80자). 비워 두면 학습 시작일(KST, `YYYY-MM-DD`)을 사용합니다. 제목이 없는 이전 기록도 날짜로 표시합니다. 학습 CLI에서는 `--run-title "서울 1월 날씨 비교"`로 지정할 수 있습니다.
   제목 아래 **실행 설명**에 실험 목적이나 변경점을 여러 줄로 작성할 수 있습니다(선택, 최대 500자). CLI에서는 `--run-description "강수형태를 추가해 비 오는 날의 오차 비교"`로 지정합니다. **성능 검증 → 모델 목록**에서 모델을 선택하면 상세정보에 설명이 표시됩니다. 설명은 MLflow와 Drive 공유본에도 포함됩니다.
6. **실제 적용 설정**에서 파라미터를 확인하고 **학습 시작**을 누릅니다. **작업 진행**에서 구간별 모델의 학습과 검증·저장 결과를 확인할 수 있습니다. 제목은 모델 manifest와 MLflow에 저장되고 Drive에도 공유됩니다. **성능 검증**에서 같은 알고리즘의 제목이 겹치면 시각으로 구분합니다. 모델 상세의 **실행 ID와 저장 위치**에서 고유 ID와 경로를 확인할 수 있습니다.

대시보드 서버가 실행 중이면 브라우저를 새로고침하거나 닫았다가 다시 열어도 **학습 → 작업 진행**에서 현재 작업 또는 마지막 작업의 결과를 확인할 수 있습니다. 같은 대시보드 서버에 연결된 브라우저에서 같은 진행 상태를 표시합니다. 대시보드 서버를 재시작하면 진행 화면의 기록은 초기화됩니다.

`train_model_c.py`는 피처와 정답을 대여소·시각 키로 결합합니다. [학습 데이터 준비](../../src/ai_backend/training/model_c_preparation.py) 단계에서 학습과 검증을 분리하고, 각 기간 안에서 연속 선택한 월끼리만 정답을 이어 씁니다. 예를 들어 1월과 3월을 학습에 선택하면 1월 말 정답에 2월 거래를 사용하지 않습니다. 저장 모델의 재검증과 독립 테스트도 선택한 평가 기간이 끝나는 시각을 기준으로 같은 규칙을 적용합니다.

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

## 실행자와 MLflow 학습 이력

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

## 모델별 순차 학습과 메모리

웹·CLI·Prefect의 최종 학습은 대여·반납 모델마다 새 프로세스를 하나씩 실행합니다. LightGBM·XGBoost·Random Forest 워커는 부모가 준비한 로컬 Parquet 경로와 범주 사전, 설정을 받아 해당 타깃에 유효한 행만 읽습니다. CatBoost는 기존 TSV와 전용 워커를 사용합니다. 모든 워커는 같은 PC의 실행 잠금을 공유합니다. 타깃마다 현재 설치된 코드를 새로 읽으므로 학습 도중에는 코드를 교체하지 마세요. 업데이트 후에는 실행 중이던 대시보드와 PC Worker를 재시작하세요.

워커가 종료되고 모델 저장과 완료 기록이 끝난 뒤 다음 타깃을 시작합니다. 이전 모델의 학습 행렬과 학습기 메모리가 다음 모델을 학습하는 동안 남지 않습니다. 프로세스 시작 비용이 있어 작은 데이터에서는 시간이 늘어날 수 있습니다. 한 모델을 학습할 수 있는 메모리는 여전히 필요합니다. 최종 학습 검증과 저장 모델 재평가는 한 달씩 처리합니다. 모델 하나를 열어 배치 예측값을 임시 디스크에 기록하고 해제한 뒤 다음 모델을 엽니다. 마지막에 같은 행의 예측을 결합합니다. 임시 디스크에는 월별 피처 사본과 모델별 예측값이 들어갑니다. 화면의 RSS는 부모와 자식 프로세스 메모리의 합계여서 공유 페이지가 중복될 수 있습니다. Optuna 탐색 후보는 기존 방식으로 학습하며 추천 설정의 최종 학습에 위 절차를 적용합니다.

## 모델별 중간 저장

네 알고리즘 모두 대여·반납 모델 하나가 완성될 때마다 모델 폴더 아래 `.partial/<실행 ID>-<시도별 임의값>/bundle/`에 저장합니다. 시도 폴더의 `progress.json`에서 학습 조건과 타깃 순서, `completed`에 기록된 파일명·바이트 수·SHA-256을 확인할 수 있습니다. 예를 들어 3번째 모델 학습 중 종료되면 1·2번째 모델 파일과 완료 기록이 남습니다.

검증 후 모든 타깃의 파일 크기와 SHA-256을 다시 확인합니다. 확인을 통과하면 모델과 검증 결과를 기존 `run-*/` 폴더로 확정하고 해당 시도의 중간 기록을 정리합니다. 최종 `manifest.json`의 `models`는 기존 파일명 매핑을 유지하며 `model_sha256`에 타깃별 체크섬을 기록합니다.

실패한 시도는 모델 목록과 Drive 게시에서 제외합니다. 같은 실행 ID로 다시 시도해도 이전 파일은 남아 있으므로 디스크 여유 공간을 확인하세요. 일반 학습의 **이어서 학습** 또는 CLI의 `--resume`으로 네 알고리즘의 완료 모델을 복원할 수 있습니다. 같은 PC의 같은 모델 저장 위치에서 데이터 버전, 학습·검증 월, 예측 시간, 설정과 공유 제한 등이 일치하고 파일 크기와 SHA-256이 맞는 모델만 재사용합니다. 일치하는 모델이 없으면 처음부터 학습합니다. 중단된 모델은 첫 반복부터 시작하며 최종 `manifest.json`의 `resumed_targets`에 복원한 타깃을 기록합니다. CatBoost의 기존 자동 체크포인트도 유지합니다. Optuna 탐색 중인 후보는 중간 저장하지 않습니다.

## LightGBM 학습 설정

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

손실함수는 `regression_l1`(절대오차), `regression`(제곱오차), `poisson`, `huber` 중에서 선택합니다. 기존 `--rounds`도 사용할 수 있습니다. 파일과 명령줄에 반복 횟수를 모두 지정하면 두 값이 같아야 합니다. 지원하는 파라미터와 범위는 [LightGBM 설정 정의](../../src/ai_backend/training/lightgbm_settings.py)에서 확인할 수 있습니다.

학습 후 `manifest.json`의 `training_settings`와 MLflow의 **Parameters**에서 기본값을 포함한 적용값을 확인합니다. 사용한 LightGBM 버전도 함께 기록합니다. Prefect의 **이어 실행**은 저장한 설정을 사용합니다. 설정을 바꿔 비교하려면 새 워크플로우를 시작합니다.

## XGBoost로 학습하기

학습 CLI와 Prefect CLI에서 `--algorithm xgboost`를 지정합니다. 같은 월별 Parquet과 타깃별 유효 행을 사용합니다. 아래 명령은 1월로 네 모델을 학습하고 2월 실적으로 검증합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm xgboost --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02
```

기본값은 CPU 히스토그램 방식과 제곱오차입니다. `--settings xgboost.json`로 절대오차·Pseudo-Huber·Poisson 손실함수, 학습률, 반복 횟수 등을 선택할 수 있습니다. 가능한 값은 [XGBoost 설정 정의](../../src/ai_backend/training/xgboost_settings.py)에 있습니다.

범주 사전은 학습 월에서만 만듭니다. 검증 월에 새로 나타난 대여소나 공휴일 이름은 결측 범주로 예측합니다. `--drive-root "$drive"`를 추가하면 UBJ 모델 4개, 피처 순서·범주 사전·학습 설정, 검증 결과와 MLflow 기록이 공유 Drive의 `models/xgboost/run-*/`에 게시됩니다. **성능 검증** 탭에서 같은 모델을 다시 열 수 있습니다.

## CatBoost로 학습하기

학습 CLI와 Prefect CLI에서 `--algorithm catboost`를 지정합니다. 같은 피처 조합과 학습·검증 월로 네 알고리즘을 비교할 수 있습니다. 다음은 기본 피처로 네 타깃을 학습·검증하고 공유 Drive에 게시하는 예입니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm catboost --profile features-base --train-months 2024-01 --validation-start 2024-02 --validation-end 2024-02 --drive-root "$drive"
```

기본값은 CPU 학습과 RMSE 손실입니다. `--settings catboost.json`로 손실함수(RMSE·MAE·Poisson·Huber), 학습률, 트리 깊이, 반복 횟수와 부트스트랩 방식을 지정할 수 있습니다. Bayesian 방식에서는 `bagging_temperature`로 표본 가중치의 변동을, Bernoulli 방식에서는 `subsample`로 표본 추출 비율을 조정합니다. [설정 정의](../../src/ai_backend/training/catboost_settings.py)

대여소 번호·요일·공휴일 이름 등 범주형 값은 문자열로 처리합니다. 결측값에 쓰는 문자열과 값 변환 규칙을 `manifest.json`에 기록해 재검증 때 복원합니다. **성능 검증** 탭에서 공유 Drive의 `models/catboost/run-*/`에 저장한 CBM 모델 4개를 다시 평가할 수 있습니다.

**메모리와 중단 후 재개.** CatBoost는 타깃마다 별도 CPU 프로세스에서 학습하고 종료한 뒤 다음 타깃을 시작합니다. 한 타깃의 전체 학습 Pool은 여전히 메모리에 들어가야 합니다. 웹·CLI·Prefect에서 최종 모델 학습이 중단되면 같은 모델 저장 위치, 피처 조합, 학습·검증 월과 설정으로 다시 실행하세요. 월별 데이터를 다시 준비하고 체크섬을 확인한 뒤, 이미 완료한 타깃은 복원하고 중단된 타깃은 첫 반복부터 학습합니다. 완료된 모델 번들은 재개 후보에서 제외됩니다.

기본 모델 폴더의 `.catboost/<조건 해시>/`에 복구용 CBM을 임시 보관하고 최종 실행 저장 후 정리합니다. `.catboost/<run_id>.jsonl`에는 타깃별 입력 내보내기, Pool 생성, 학습 반복, 작업 종료 시점의 메모리 표본을 남깁니다. `parent_rss_bytes`와 `worker_rss_bytes`는 각 프로세스의 실제 메모리 사용량(RSS), `available_bytes`는 당시 시스템 가용 메모리입니다. 표본 사이의 순간 최대치는 더 클 수 있습니다. Optuna도 타깃별 프로세스를 사용하며 탐색 재개 단위는 기존의 Trial입니다.

최종 CatBoost 학습 중 부모 프로세스가 3초마다 메모리를 관측합니다. 로컬 JSONL의 `phase`는 마지막으로 시작한 단계, `elapsed_s`는 해당 타깃의 경과 초, `worker_peak_sample_bytes`는 관측한 자식 RSS 최댓값입니다. 작업 프로세스가 비정상 종료되면 종료 코드와 마지막 관측값을 남기고, 학습 화면과 MLflow 실패 요약에서 타깃·단계·로그 위치를 확인할 수 있습니다. PC나 부모 프로세스 전체가 종료된 경우에는 JSONL에 이미 기록된 표본까지 확인할 수 있습니다.

**임시 디스크 선택.** 각 PC의 `.env`에 `MODUTA_SCRATCH_DIR=D:/moduta-temp`처럼 로컬 SSD 폴더를 지정하고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 시작합니다. 기본값은 OS 임시 폴더입니다. 학습 탭에서 경로와 여유 공간을 확인할 수 있습니다. 월별 학습셋 생성·검증 복사본·DuckDB 작업 파일·LightGBM·Random Forest 메모리맵·CatBoost TSV가 해당 경로를 사용합니다. 검증 원본 복사와 메모리맵은 필요한 바이트를 미리 검사하고, 크기가 입력에 따라 달라지는 TSV는 최종 학습 JSONL에 생성 전후의 여유 바이트와 실제 파일 크기를 기록합니다. 정상 종료와 처리 가능한 예외 시 작업별 임시 폴더를 정리합니다. 결과 게시용 임시 파일은 원자적 이동을 위해 목적지 옆에 만듭니다.

**동시 실행.** 같은 PC·OS 계정에서는 데이터셋 생성, 학습, 튜닝, 재검증, 통합 워크플로우 중 하나를 실행할 수 있습니다. 다른 브라우저 창이나 CLI에서 동시에 요청하면 데이터 준비 전에 사용 중임을 알립니다. 워크플로우 안에서 시작한 생성·튜닝·학습은 같은 작업으로 이어집니다. Windows 잠금 위치는 `%LOCALAPPDATA%/MoDuTa/training-platform.lock`입니다. 실행이 끝나거나 프로세스가 종료되면 OS가 잠금을 해제하므로 파일을 수동으로 지울 필요가 없습니다.

## Random Forest로 학습하기

**학습** 또는 **워크플로우** 탭에서 **Random Forest**를 고릅니다. CLI의 알고리즘 ID는 `random_forest`입니다. 다른 모델과 같은 월별 학습셋을 사용합니다. 비교할 때는 피처 조합, 학습·검증 월, 선택 지표를 맞춥니다.

다음 명령은 Drive 학습셋에서 대여·반납 모델 4개를 순서대로 학습하고 결과를 공유합니다. 로컬 학습셋을 사용할 때는 `--dataset-dir`을 생략합니다.

```powershell
uv run --locked python -m ai_backend.training.train_model_c --algorithm random_forest --dataset-dir "$drive\training_sets" --profile features-holidays-weather-precipitation-events-wx2 --train-months 2022-01 --validation-start 2022-02 --validation-end 2022-02 --drive-root "$drive"
```

대여소 번호 등 문자열은 학습 월에서 만든 정수 코드로 변환합니다. 처음 보는 문자열과 결측은 `NaN`으로 처리합니다. 트리는 코드를 수치로 비교하므로 코드 순서가 분할에 영향을 줄 수 있습니다. **성능 검증** 탭에서 `models/random_forest/run-*/`의 공유 모델을 선택하면 학습 시점의 피처 순서와 범주 코드를 복원합니다. 팀에서 생성한 `.skops` 파일과 manifest를 함께 사용하고, `uv sync --locked`로 학습 PC와 scikit-learn 버전을 맞춥니다.

| [설정](../../src/ai_backend/training/random_forest_settings.py) | 기본값 | Optuna 기본 탐색 범위 |
| --- | ---: | ---: |
| 모델별 트리 수 `rounds` (`n_estimators`) | 100 | 50~300 |
| 최대 깊이 `max_depth` | 12 | 6~16 |
| 잎 노드 최소 표본 `min_samples_leaf` | 30 | 5~100 |
| 분할 후보 피처 비율 `max_features` | 0.7 | 0.3~1.0 |
| 트리마다 복원 추출할 행 비율 `max_samples` | 0.2 | 0.05~0.5 |

기본 손실은 `squared_error`이고 `absolute_error`도 선택할 수 있습니다. 복원 추출은 항상 켜져 있으며 난수 시드는 42, 동시 작업 수 `n_jobs`는 2가 기본입니다. 메모리가 부족하면 `n_jobs`를 1로 낮추고 짧은 기간부터 확인하세요. `max_samples`는 트리별 추출량만 조절합니다. 전체 학습 입력은 여전히 필요합니다.

### 메모리와 저장 모델 재검증

[측정 스크립트](../../scripts/benchmark_random_forest.py)는 임시 폴더에서 학습·검증·저장 후 모델을 다시 불러옵니다. 기본값은 서울·Random Forest·60분입니다. `--algorithm`으로 lightgbm, xgboost, catboost, random_forest를 선택하고 `--region`과 `--max-minutes`로 지역과 예측 시간을 지정합니다. 복원 전후의 검증 월과 판본, 선택한 피처, 구간별·누적·통합 수요 지표와 후보·유효 표본 수, 재고 지표·확보 표본·실패 월·경고를 대조합니다. 정답 합이 0인 WAPE와 정답 분산이 0이거나 표본이 한 개인 R²는 양쪽에서 모두 미산출이면 일치로 봅니다. 두 번 모두 실측 자료가 없으면 재고 표본은 0입니다. 결과 JSON의 `inventory_notes`와 `local_only`를 확인합니다. 진행 상황은 표준 오류로 출력합니다. 측정용 모델과 MLflow 기록은 종료할 때 정리하며 Drive에 게시하지 않습니다.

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

`stage_seconds`는 진행 이벤트 사이의 경과 시간(초)입니다. 재고 입력 사본을 만들 때는 해당 비용(`inventory_snapshot`)을 따로 표시하며 학습·검증·저장 시간에 포함합니다. 초기화와 검증 사본 준비(prepare), 월별 결합·인코딩(data), 워커 실행과 타깃 저장(fit), 검증·진단(score), 결과 저장(save), 모델 복원·재검증(reload)을 포함합니다. 순수 추론 시간은 별도로 측정합니다. [전후 측정과 실제 실험 계획](../model-c-optimization.md)에서 비교 조건과 표본 기준을 확인하세요.

측정 JSON에서 `sampled_peak_rss_bytes`는 부모, `sampled_worker_peak_rss_bytes`는 하위 프로세스 전체, `sampled_combined_peak_rss_bytes`는 같은 시점의 부모와 하위 프로세스 RSS 합계 중 단계별 최댓값입니다. 여러 프로세스가 공유하는 메모리는 중복 집계될 수 있습니다. Windows의 `windows_peak_working_set_bytes`는 부모만 포함합니다.

임시 디스크에는 타깃 하나당 `유효 학습 행 수 × (4 × 피처 수 + 8)`바이트의 메모리맵을 만듭니다. 월별 중간 파일, 검증 사본, DuckDB 임시 파일, 모델을 위한 공간도 따로 확보하세요.
