# 서울·대전 공통 학습셋 인계 · [#74](https://github.com/MoDuTa/ai-backend/issues/74)

## 판본을 고르는 방법

[화면 검수](../Design.md#공통-학습셋-화면-검수)와 [CLI 예시](../README.md#서울대전-월별-공통-학습셋)를 참고한다. 공통 생성은 선택 기능이다. 기존 V3 명시적 생성은 준비 가능한 교집합과 기존 경로를 사용한다. 새 기능은 해당 지역에서 월별 생성 코드가 지원하는 묶음을 모두 저장한다. 서울은 등록한 사용자 피처도 대상이다. 대전은 대전 등록표의 지원 묶음으로 한정한다. 파일 탐색으로 찾은 미등록 자료는 넣지 않는다.

예측 시간별 루트와 지역별 경로 아래 `features-unified1-<스키마 해시 앞 20자리>-r<판본>/YYYY-MM/`을 사용한다. 월별 파일은 아래 네 개다.

| 파일 | 생성·검증 기준 |
| --- | --- |
| features.parquet | 대여소 × KST 예측 시각 10분 키를 유지한다. 열 순서와 Arrow 자료형을 검사한다. 선택 자료가 없으면 형이 지정된 NULL을 쓴다. |
| targets.parquet | 기존 구간별 대여·반납 정답과 정책을 유지한다. 선택 피처 결측으로 행을 제거하지 않는다. |
| manifest.json | 기존 schema_version 2에 unified_schema.version 1, schema_id, revision, quality_sha256을 추가한다. feature_groups는 전체 스키마, missing_optional_groups는 해당 월 입력이 없는 묶음이다. 사용자 정의, 원본 체크섬, 정책과 local_only를 유지한다. |
| quality.json | dataset_id와 schema_id를 대조한다. column_coverage와 group_coverage에 valid, missing_days, partial_days를 남긴다. missing_feature_days는 피처 행 자체가 없는 날짜다. |

같은 판본의 기존 월은 덮어쓰지 않는다. 입력을 추가하거나 바꾼 경우 새 번호를 정하고 재사용할 기간을 지정한다. 직전 판본과 스키마, 사용 입력 버전, 결측 묶음, 카탈로그, 공유 제한이 일치하는 월은 파일 무결성을 확인하고 독립 사본을 만든다. 명세의 reused_revision에 원래 번호를 남기고 데이터셋 ID를 유지한다. 사본의 디스크 공간이 필요하다. 새 입력이 적용되는 월과 과거 이력, 다음 달 정답 경계 등을 다시 확인한다. 연도 단위 원본의 해시가 바뀌면 해당 파일을 참조한 여러 월이 재계산될 수 있다. 생성·공유·평가 PC 모두 같은 버전의 코드를 사용한다.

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

## 임시 자료 검증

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
