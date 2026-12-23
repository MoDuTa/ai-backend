# 서울·대전 공통 학습셋 인계 · [#74](https://github.com/MoDuTa/ai-backend/issues/74)

## 판본을 고르는 방법

[화면 검수](../Design.md#공통-학습셋-화면-검수)와 [CLI 예시](training/README.md#서울대전-월별-공통-학습셋)를 참고한다. 공통 생성은 선택 기능이다. 기존 V3 명시적 생성은 준비 가능한 교집합과 기존 경로를 사용한다. 새 기능은 해당 지역에서 월별 생성 코드가 지원하는 묶음을 모두 저장한다. 서울은 등록한 사용자 피처도 대상이다. 대전은 대전 등록표의 지원 묶음으로 한정한다. 파일 탐색으로 찾은 미등록 자료는 넣지 않는다.

예측 시간별 루트와 지역별 경로 아래 `features-unified2-<스키마 해시 앞 20자리>-r<판본>/YYYY-MM/`을 사용한다. 월별 파일은 추정 근거가 있으면 다섯 개, 없으면 네 개다.

| 파일 | 생성·검증 기준 |
| --- | --- |
| features.parquet | 대여소 × KST 예측 시각 10분 키를 유지한다. 열 순서와 Arrow 자료형을 검사한다. 선택 자료가 없으면 형이 지정된 NULL을 쓴다. |
| targets_recorded.parquet | 서울 기록·확인 기준 T01 또는 대전 정책 A. 기준이 다른 월은 한 실행에 섞지 않는다. |
| targets_estimated.parquet | 서울 추정 0건 포함 T02 v2 또는 대전 V4 B·C 공용. 서울의 마지막 추정 시각과 대전의 구간별 추정 칸 수는 학습 피처에서 제외한다. |
| manifest.json | schema_version 2에 unified_schema.version 2, schema_id, revision, quality_sha256을 기록한다. feature_id는 피처 SHA-256이다. target_files가 파일별 준비 상태, 판정 근거, 정책 규칙과 해시를 보관한다. feature_groups는 전체 스키마, missing_optional_groups는 해당 월 입력이 없는 묶음이다. 사용자 정의, 원본 체크섬, 정책과 local_only를 유지한다. |
| quality.json | dataset_id와 schema_id를 대조한다. target_files에 정답별 유효 행·추정 구간 수와 미준비 사유를 남긴다. column_coverage와 group_coverage에 valid, missing_days, partial_days를 남긴다. missing_feature_days는 피처 행 자체가 없는 날짜다. |

기존 단일 targets.parquet과 공통 v1은 이전 경로에서 생성 시점의 정책으로만 읽는다. v2의 월별 dataset_id는 기록 정답과 피처 해시로 고정한다. 실행 시 선택한 정답과 피처의 결합 해시, 두 파일의 개별 해시, 정책·버전과 기준을 함께 남긴다. 대전 B·C의 결합 해시가 같아도 정책과 가중치가 다른 캐시·체크포인트·Study는 재사용하지 않는다. 서울 T02는 추정 칸의 28일 뒤가 분할 경계에 닿거나 넘으면 해당 구간을 가린다. 자체 점수는 같은 정답 기준끼리 순위를 매긴다. T01과 T02는 Q04로 비교한다.

추정 근거만 보충했다면 같은 판본·월의 생성을 다시 실행한다. 기존 입력과 피처·기록 정답의 해시, 지역, 내부 ID, 키와 판본을 확인한 뒤 추정 파일을 추가하고 품질표와 명세를 갱신한다. 로컬과 Drive 모두 기존 피처와 기록 정답을 다시 쓰지 않는다. 기간에 표시하는 수는 경계 적용 전 품질 집계다. 원본 자체가 바뀐 경우에는 기존 월을 덮어쓰지 않는다. 입력을 추가하거나 바꾼 경우 새 번호를 정하고 재사용할 기간을 지정한다. 직전 판본과 스키마, 사용 입력 버전, 결측 묶음, 카탈로그, 공유 제한이 일치하는 월은 파일 무결성을 확인하고 독립 사본을 만든다. 명세의 reused_revision에 원래 번호를 남기고 데이터셋 ID를 유지한다. 사본의 디스크 공간이 필요하다. 새 입력이 적용되는 월과 과거 이력, 다음 달 정답 경계 등을 다시 확인한다. 연도 단위 원본의 해시가 바뀌면 해당 파일을 참조한 여러 월이 재계산될 수 있다. 생성·공유·평가 PC 모두 같은 버전의 코드를 사용한다.

서울 T01·대전 A 워크플로우는 기존 공유 월의 피처·기록 정답·입력 판본과 품질 집계를 대조한다. 양쪽 학습셋의 파일 무결성과 공유 제한 검사를 통과한 같은 기록본은 추정 정답의 판본이나 누락 사유가 달라도 재사용한다. 추정 정답이 없는 월을 수동으로 게시할 때는 누락 사유까지 포함한 명세를 비교한다. Drive에 추정 정답만 추가된 경우에는 기존 공유본을 유지한다.

워크플로우에서 서울 T01·대전 A로 기존 로컬 월을 재사용할 때는 추정 근거가 새로 생겨도 추정 정답을 보완하지 않는다. 보완 도중 중단됐다면 필요한 경우 백업에서 품질표를 복구하고, 명세에 반영되지 않은 추정 파일은 그대로 둔다. 새 월을 만들거나 데이터 목록·생성에서 기간 생성을 실행하면 준비된 추정 근거를 사용한다. 서울 T02·대전 B·C는 추정 정답이 필요하므로 보완 시 기존 파일과 판본이 다르면 중단한다.

최초 게시에는 준비된 정답을 모두 포함한다. 기존 월에 대해 T01·A를 실행할 때는 공유본을 읽기만 한다. 다른 PC가 추정 파일이나 품질표를 교체하다 중단해도 유효한 기록본이 있으면 진행한다. 추정 정답 보완이 필요하면 기간 생성에서 다시 게시하거나 서울 T02·대전 B·C로 실행한다. 이때 로컬 임시 폴더에서 추정 정답·품질표·명세의 체크섬을 확인하며 기존 기록본의 품질 집계나 이미 게시된 추정 정답 판본이 다르면 중단한다.

기간 생성 중 로컬 저장 후 명세나 공유 제한을 읽을 수 없으면 **공유 전 검사 실패**와 로컬 저장 위치를 표시한다. 앞서 게시한 월은 유지되며, 해당 월의 파일과 접근 권한을 확인한 뒤 다시 시도할 수 있다.

Drive에서 추정 정답을 보완할 때는 명세 교체가 끝날 때까지 기존 품질표를 `.share-*.bak`에 보존한다. 게시가 중단돼도 명세와 교체 중인 품질표에 대응하고 원래 해시가 맞는 백업만 읽는다. 이때 서울 T01과 대전 A는 계속 사용할 수 있다. 추정 정책은 같은 완료본을 다시 게시해 명세 교체가 끝난 뒤 선택한다. 로컬 보완은 생성 잠금 안에서 이전 품질표를 복원한다.

같은 파일시스템의 게시자는 판본 폴더의 `.append-YYYY-MM.lock`으로 한 달씩 보완한다. 다른 게시자가 사용 중이면 완료 후 재시도한다. 잠금 파일은 작업이 끝난 뒤에도 남는다. 동기화된 별도 PC 사이에는 운영체제 잠금이 전달되지 않을 수 있으므로 공유 게시 취소 시 추정 파일을 삭제하거나 품질표를 되돌리지 않는다. 기간 조회 중 보완이 완료되면 같은 피처와 기록 정답의 명세·품질표를 한 번 다시 읽는다. 서울 T01·대전 A로 월을 재사용하거나 검증하는 도중 보완이 끝나도 같은 방식으로 확인한다. 추정 정책의 월별 검증은 처음 읽은 판본을 유지한다. 판본이 다른 월이나 손상된 파일은 계속 거부한다.

공통 학습셋을 CLI로 생성할 때 로컬 전용 자료가 포함돼 있으면 `--output-dir`을 `--drive-root` 밖의 로컬 폴더로 지정한다. 워크플로우는 제한된 월의 게시를 건너뛰고 해당 월을 사용한 모델과 Optuna Study를 로컬에 저장한다. 완료된 로컬 전용 Study의 체크섬은 재개 검증에 사용하며, 추천 Trial을 불러올 때도 공유 Drive를 조회하지 않는다. 공유 가능한 월의 게시 오류는 기존처럼 실행 기록에서 확인하고 재시도한다.

## 피처 선정과 실행

예를 들어 한 열의 유효값이 0/100행과 180/200행이면 학습 보유율은 180/300행으로 60%다. 검증 구간은 따로 계산한다. 묶음은 한 열이라도 유효한 행을 센다. 묶음이 100%여도 한 열이 비어 있을 수 있으므로 열별 상세를 확인한다. 공휴일 이름은 평일에 비어도 정상이다.

| 상태 | 동작 |
| --- | --- |
| 사용 가능 | 두 기간 모두 충족한다. 기본 선택과 자동 조합 후보에 넣는다. |
| 일부 결측 | 학습·검증 중 일부만 비었다. 직접 선택할 수 있다. |
| 검증 자료 없음 | 검증 기간의 유효값이 없다. 경고를 확인하고 직접 선택할 수 있다. |
| 학습 불가 | 학습 기간의 유효값이 없어 선택을 차단한다. |
| 미확인 | 공통 판본의 품질표 누락, 판본 불일치 또는 행 수 이상을 확인한다. |

기간 변경은 월별 명세와 품질표만 합산한다. 실제 학습에서는 기간 경계와 유효 정답을 반영한 뒤 타깃별로 선택 묶음이 모두 비어 있으면 중단한다. 독립 테스트 월은 선정에서 배제한다. 모델 평가지표의 표본 수와 피처 보유율은 별도로 기록한다.

기존 training_features 생략은 전체 열, 빈 목록은 필수 열만 의미한다. 새 화면에서 자동 선택을 확정하면 명시적인 목록을 전달한다. 첫 워크플로우에서 월별 파일이 준비되지 않았으면 품질 확인 후 자동 선택과 월별 ID를 고정한다. 직접 선택과 자동 조합 비교는 필요한 월을 먼저 생성한 뒤 진행한다. 재개 시 그룹과 월별 버전을 대조한다. 공유 제한은 묶음을 학습에서 제외해도 해제되지 않는다.

## 공통 v2 관련 테스트

임시 Drive와 소규모 월별 자료로 서울 T01·T02와 대전 A·B·C를 전환했다. 추정 정답 추가 전후의 피처·기록 정답 보존, 저장 중단 복구, 준비되지 않은 월의 실행 차단, B·C 학습 가중치 및 캐시 분리, A·C·T02의 Optuna 재개를 검사했다. 일반 학습, 화면, 워크플로우와 기존 단일 정답 호환성을 포함해 21개 테스트 모듈에서 중복을 제외한 343건이 통과했다. 수정한 항목은 재실행 결과를 반영했다. 실제 자료 전환과 전체 회귀는 이번 검사에서 제외했다.

최종 검토에서는 9개 모듈에서 관련 테스트 67건을 확인했다. 이전 검사와 겹치는 사례를 포함하므로 두 건수를 합산하지 않는다. 워크플로우 복구 중 추정 근거가 새로 생겨도 원래 명세와 다른 품질표를 쓰지 않는지, 모델·Trial 설정 복원 시 요청한 공통 판본이 없으면 다른 학습셋으로 대체하지 않는지 확인했다. CLI는 같은 설정 파일에서 정답 정책과 선택 피처를 함께 읽는다. 대전 설정 재사용 화면 검사는 병행 실행 중 대기 시간을 초과한 뒤 동일한 제한 시간으로 개별 재실행해 통과했다.

핵심 경로를 다시 확인하려면 동기화된 Python 3.13 환경에서 다음 명령을 실행한다.

```powershell
uv run --no-sync pytest -q tests/test_target_bundle.py tests/test_queue_staging.py tests/test_unified_workflow.py tests/test_unified_ui.py
```

## 공통 v1 임시 자료 검증 이력

Windows, CPython 3.13.18, uv 0.13.10, OMP_NUM_THREADS=2에서 작은 임시 Drive로 측정했다. pytest 프로세스의 최대 작업 집합은 521.55 MiB였다. 두 지역과 라이브러리를 포함한 프로세스 값이다. 별도 전체 회귀 검사도 실행 중이었다. 생성은 3개월 generate 소요 시간 합계, 목록은 output_profiles 한 번, 보유율은 period_report 한 번이며 실제 Drive 성능은 별도 측정이 필요하다.

| 임시 입력 | 생성 | 목록 | 보유율 계산 | 날씨 묶음 학습 · 검증 |
| --- | ---: | ---: | ---: | --- |
| 서울 1곳, 2024-05~07 | 2.112초 | 1.66ms | 5.89ms | 12/8,784 · 4,464/4,464 |
| 대전 2곳, 2025-05~07 | 1.319초 | 5.02ms | 6.15ms | 12/17,568 · 8,928/8,928 |

서울은 사용자 정의가 없는 30개 묶음에 키를 포함한 100열, 대전은 내부 ID가 없는 16개 묶음에 69열을 확인했다. 두 지역 모두 날씨의 6월 group_coverage에서 valid는 12, missing_days는 2~30일, partial_days는 1일이다. 5월은 전체 결측, 6월은 일부 결측, 7월은 전체 유효다. 5월을 학습에서 빼도 6월의 유효값 12행과 7월 검증 값은 유지된다. 실제 강수량 0도 유효하다. 네 알고리즘의 결측 학습·저장·재검증은 대전 소형 표본으로 확인한다. Optuna는 대전에서 1 Trial만 실행해 게시 실패 후 재개와 일반 학습의 입력 열을 비교한다.

~~~powershell
uv sync --locked --python 3.13 --group rl
uv run --no-sync pytest -q -s tests/test_unified.py tests/test_unified_ui.py tests/test_unified_workflow.py
uv run --no-sync pytest -q tests/test_monthly_selection.py tests/test_monthly_feature_selection.py tests/test_daejeon_monthly_dc.py
uv run --no-sync pytest -q tests/test_training_feature_selection.py tests/test_training_features_ui.py tests/test_feature_experiments.py
uv run --no-sync pytest -q tests/test_regional_workflow.py tests/test_regional_tuning.py tests/test_dataset_sharing.py tests/test_private_dataset.py
uv run --no-sync pytest -q tests/test_model_c_metrics.py tests/test_model_c_training.py tests/test_model_evaluation_ui.py tests/test_evaluation_periods.py tests/test_workflow_comparison.py tests/test_tuning_comparison.py tests/test_q04.py tests/test_training_workflow.py
uv run --no-sync ruff check .
uv build
# PR 병합 전 전체 회귀
uv run --no-sync pytest -q --ignore=data
~~~

### 8b279a97 기반 검증 기록

- 전체 회귀 검사는 실행을 시작할 때 수집한 1,767건 중 1,761건이 통과했고 Q04 6건이 실패했다. 수정 후 pytest --lf로 실패한 6건을 모두 재확인했다. 이후 통합 전 최종 코드로 전체 1,781건을 다시 실행해 모두 통과했다. Ruff, 패키지 빌드와 git diff --check도 통과했다.
- 인계 문서의 회귀 목록과 당시 추가 사례를 함께 실행해 217건이 통과했다. 최종 추가 사례 20건도 별도로 통과했다. 두 실행에는 중복된 사례가 있다.
- Q04의 예제 모델 6개 파일을 LightGBM이 한글 절대 경로에 직접 쓰지 못했다. 실제 모델 저장과 동일하게 Python에서 UTF-8로 저장하도록 테스트 준비 코드를 바꾼 뒤 Q04 14건과 알고리즘별 저장 설정 복원 4건을 통과했다.
- 두 지역 브라우저 화면은 임시 자료로 확인했다. 실제 Drive 게시, 실데이터 이전 및 부하 측정은 수행하지 않았다.

### 92873893 통합 검증

2026-12-22에 Python 3.13.18과 CI의 rl 의존성 그룹으로 관련 회귀 414건과 공통 학습셋·교차 검증 22건을 실행했다. JUnit 결과에서 중복을 제외한 436건이 모두 통과했다. 실패, 오류, 건너뜀은 각각 0건이다. Ruff, 패키지 빌드, git diff --check도 통과했다.

[PR #75](https://github.com/MoDuTa/ai-backend/pull/75)의 평가 지표와 공통 학습셋을 함께 검사한다. Q04 예제 모델의 한글 경로 저장 처리는 양쪽이 같아 develop의 UTF-8 저장 코드를 사용한다. `run_workflow_steps`에서 선택 묶음과 월별 ID를 확정하고, `validate_and_publish`에서 통합 점수와 MLflow 기록을 대조한다. `ModelRun.check_features`의 스키마 검사와 `saved_report`의 평가 표본 검사를 함께 유지한다.

| 임시 자료 | 비교 조건 | 확인 결과 |
| --- | --- | --- |
| 서울 2024-05 학습, 06 검증 | 월 묶음만 넣은 V3 전체 열과 공통 판본에서 월 묶음만 직접 선택 | 입력 순서와 통합 지표 일치. 후보 100건, 실제 88건. 점수 파일의 열 순서가 달라지면 카탈로그 조회에서 제외 |
| 대전 2025-06 학습, 07 검증 | V3 기본 학습셋 전체 열, 공통 판본 필수 입력만, 검증 월에 값이 없는 날씨 직접 선택 | 모두 후보 1,160건, 실제 1,158건. 같은 공통 판본을 사용한 두 실행의 월별 데이터셋 ID 일치 |

위 건수는 구간별 대여·반납을 합친 `pooled_flows` 기준이다. 네 알고리즘에서 최초 저장값과 카탈로그 조회 및 재평가의 MAE·MSE·RMSE·WAPE·R²·Bias를 대조한다. 모델 선택에는 기존 MAE·MSE·RMSE만 사용한다. 통합 후 전체 회귀는 PR 병합 직전에 실행한다.

## 서울·대전 학습 화면 예시

아래는 임시 Drive의 60분 합성 자료로 `tests/test_unified_ui.py`의 정책 전환 사례를 연 화면이다. **월** 묶음은 두 지역 모두 전 행에 값이 있다. 정답 수는 기간 경계를 적용하기 전의 0~30분 대여 타깃으로, `quality.json`의 `target_files`에서 추정 정답 파일을 기준으로 읽었다.

| 지역과 정책 | 학습 월 → 검증 월 | 월 피처 유효 행 수 (학습 / 검증) | 유효 정답 수 (학습 / 검증) |
| --- | --- | ---: | ---: |
| 서울 T02 | 2024-01 → 2024-02 | 8,784 / 8,352 | 10 / 16 |
| 대전 C | 2025-06 → 2025-07 | 8,640 / 8,928 | 291 / 291 |

| 서울에서 추정 0건 포함 선택 | 대전에서 정책 C 선택 |
| --- | --- |
| [![서울 T02와 기간별 피처 보유율](images/unified-seoul.png)](images/unified-seoul.png) | [![대전 C와 기간별 피처 보유율](images/unified-daejeon.png)](images/unified-daejeon.png) |

### 재배치 예측기와 서울 API 검수

`tests/test_unified_inference.py`에서 120분 모델을 사용한다. 서울 T01·T02는 검증 이후 월의 피처와 명세만으로 30·60·120분 예측과 판본을 확인한다. 대전 C는 검증 월의 피처로 내부 ID 연결과 월 교체 실패 후 복구를 확인한다. 이 사례로 독립 평가 점수를 산출하지 않는다. 공통 v2는 `ModelCSource`에서 피처 사본의 해시, 모델의 선택 열, 스키마와 실제 열 순서·자료형을 확인한다.

## 변경 지점과 통합 확인

| 단계 | 담당 모듈과 확인할 계약 |
| --- | --- |
| 01~02 | features/unified, monthly_inputs, custom_features와 flows/monthly_selection에서 스키마, 사용자 정의와 입력 오류를 구분한다. |
| 03~04 | features/build_monthly_dataset, daejeon_monthly, daejeon_context에서 지역별 기존 계산 결과를 고정 열 순서로 출력한다. |
| 05~06 | features/monthly_quality, dataset_catalog, dataset_sharing, flows/monthly_pipeline, ui/data_workspace, monthly_selection에서 월별 명세와 품질표를 확인한다. |
| 07~08 | training/feature_coverage, feature_selection, model_c_preparation, model_catalog와 ui/dashboard, training_features에서 기간별 판정과 실제 입력 검사를 연결한다. |
| 09 | flows/workflow_state, training_pipeline, feature_experiments와 ui/workflow_workspace, workflow_experiments, tuning_workspace에서 선택한 묶음과 판본을 전달한다. |
| 10 | tests/test_unified*.py와 지역별 안내, 기존 회귀 검사로 확인한다. |

- **#72**에서 dashboard 또는 model_catalog의 저장 모델 조회와 재검증을 변경한다면 check_features에서 스키마와 실제 열을 대조하는 검사를 유지한다. 평가 표본 선정과 완료 상태는 이 변경 범위에 포함하지 않는다.
- **#73**에서 model_c_preparation, training_pipeline, workflow_state 또는 튜닝 화면을 변경한다면 training_features, expected_datasets, pinned_datasets와 실제 feature_columns를 대조한다. 캐시 재사용 시에도 분할 경계와 유효 정답에 연결된 표본 검사를 유지한다. 탐색 알고리즘이나 캐시 정책은 변경하지 않는다.
- 병합 시점의 실제 변경 파일을 대조하고, 최신 develop에서 의존성을 동기화한 뒤 동일 검사를 반복한다. 실제 자료의 생성·전환과 대규모 성능 실험은 별도 승인 후 수행한다.
