# 모두타 AI 백엔드 작업 가이드

모두타 AI팀은 **하나의 학습 관리 플랫폼에서 서울 따릉이와 대전 타슈의 데이터 준비, 지도학습, 강화학습, 시뮬레이션과 성능 검증을 관리**합니다. 10분마다 대여소별로 향후 30·60·120분의 대여·반납 수요를 예측하고, 이 예측을 활용한 재배치 정책이 이용 실패와 운영 비용에 미치는 영향을 검증합니다.

## 확정한 개발 방향과 역할 분담

**이번 버전의 기능 범위는 원칙적으로 동결합니다.** 기존 기능 안정화, 지역별 모델 학습과 선정, 실자료 기반 시뮬레이션 검증, 서비스 API 연동과 시연을 우선합니다. 이 과정에 필요한 개선은 계속 진행하고, 범위를 넓히는 새 기능이나 기술 도입은 팀과 협의합니다.

| 역할 | 담당 범위 | 주요 결과물 |
| --- | --- | --- |
| 파트장 | 서울 따릉이의 데이터 정제·피처 설계부터 지도학습과 강화학습, 시뮬레이션 검증까지 | 서울 수요예측 모델·재고 평가표, 마일리지 단독 정책 E와 트럭 개입률을 포함한 공동 정책 F의 효과·비용 비교 |
| 파트원 | 대전 타슈의 데이터 정제·피처 설계부터 지도학습과 강화학습, 시뮬레이션 검증까지 | 대전 수요예측 모델·평가표, C·E 지급 효과·비용 비교와 지역 전용 F 운영 검증 |
| AI | 두 사람이 수시로 협의해 나누는 공통 플랫폼 개선 | 학습·튜닝·이력 공유, 공통 시뮬레이션 엔진, 평가 기준, 추론 API와 두 지역 회귀 검증 |

- **지역별 작업**은 해당 지역 담당자가 맡습니다. 입력 자료, 대여소 식별 기준, 피처·정답, 모델과 정책 설정, 실행 결과는 지역별로 구분합니다. 서울의 실측 재고 평가나 지급 규칙을 대전에 그대로 적용하지 않습니다.
- **공통 작업**은 변경 목적과 두 지역에 미치는 영향을 공유하고 작업자를 정합니다. 공통 실행·저장·평가 코드를 재사용하고 지역 차이는 입력 변환과 설정에 둡니다. 변경 후 서울·대전에서 확인한 범위와 남은 제약을 함께 인계합니다.
- **WBS 4.1**은 한 행에 한 작업, 한 수행인력, 한 진행률을 기록합니다. 두 지역에서 따로 진행하는 학습·검증은 각각의 담당자 행으로 관리하고 공동 작업은 `AI`로 표시합니다.

## 월별 공통 학습셋 작업 규칙

- 공통 v2는 피처와 기록 정답을 고정하고 근거가 갖춰진 월에 추정 정답을 추가합니다. [정답 선택](src/ai_backend/features/target_bundle.py)에서 지역과 정책을 검증합니다. 대전 B와 C의 파일 해시는 같으므로 실행·재개 조건에는 정책 ID와 버전, 가중치도 포함합니다. 검증과 독립 테스트 점수에는 가중치를 적용하지 않습니다. 단일 정답 폴더의 기준은 바꾸지 않습니다.
- 공통 생성은 [지역별 스키마](src/ai_backend/features/unified.py)와 기존 등록표의 출력 열을 같이 확인합니다. 새 열의 물리형과 계산 버전을 명시합니다. 같은 이름의 사용자 정의라도 내용이 바뀌면 다른 ID를 씁니다. 기존 폴더와 명세는 보존합니다.
- 필수 자료와 정답 근거, 선택 입력 부재, 읽기·키 오류를 분리합니다. 선택 입력이 빠진 달도 같은 형식으로 저장합니다. 행 자체가 없는 날과 값이 없는 날은 각각 집계합니다.
- [기간 판정](src/ai_backend/training/feature_coverage.py)은 학습·검증 월의 품질표만 합산합니다. 독립 테스트 월을 후보 선정에 넣지 않습니다. 자동 선택을 확정하면 묶음 목록과 월별 데이터셋 ID를 저장합니다. 기존 전체 열과 필수 입력만의 의미를 유지합니다.
- [검증 절차](docs/unified-training-dataset.md)에 따라 임시 Drive에서 두 지역과 구형 자료를 확인합니다. 입력이 바뀌면 직접 영향을 받는 달과 참조 구간이 겹치는 달을 새 판본에서 확인합니다. 실제 공유 자료의 전환은 별도 작업입니다.

## V3 피처 비교 빠른 시작

**저장 모델 설정 재사용**은 서울·대전 모두 **성능 검증 → 같은 지역 모델 선택 → 저장된 학습 설정 → 이 모델 설정으로 새 학습**에서 시작합니다. 학습 탭의 사용자 정의 모드에서 알고리즘·파라미터와 피처 선택을 확인하고 학습셋, 예측 시간, 학습·검증 월을 정한 뒤 직접 시작합니다. 원본 모델의 검증·튜닝 월은 독립 테스트에서 제외하고 로컬 전용 제한을 유지합니다. 전체 설정이 없는 이전 모델에서는 복사 버튼이 표시되지 않습니다.

**선택 학습 모델의 공유와 평가**는 게시 PC와 평가 PC 모두 V3로 업데이트한 뒤 진행합니다. 서울·대전 공통으로 예측 시간별 모델 루트 아래에서 전체 피처 모델은 `<알고리즘>/run-*/`, 직접 선택 모델은 `v3/<알고리즘>/run-*/`에 게시합니다. 필수 입력만 선택한 경우도 직접 선택에 해당합니다. 구버전은 학습셋에 남은 추가 열 때문에 선택 모델을 재검증·독립 테스트하거나 서울 Q04로 평가할 수 없습니다. V3는 두 경로를 함께 조회하며 기존 파일을 옮기지 않습니다. 이전 시험판에서 이미 기존 경로에 게시한 선택 모델도 V3에서 평가합니다.

**한 조합만 학습할 때**는 서울·대전의 **학습 → 월별 데이터**에서 예측 시간에 맞는 학습셋 위치와 피처 조합, 학습 월과 검증 기간을 선택합니다. **학습 피처 → 직접 선택**에서 필요 없는 묶음을 빼고 학습을 시작합니다. 예를 들어 월·주말·계절이 들어 있는 같은 학습셋에서 계절만 뺄 수 있습니다. 선택을 모두 지우면 필수 입력만 사용합니다. 기본값 **전체 피처**는 기존 학습 가능 열을 모두 사용합니다. 선택 가능한 묶음이 없는 학습셋에는 선택기가 표시되지 않습니다.

원본 월별 파일은 유지됩니다. 선택은 메모리 예상, 일반 학습과 새 Optuna 탐색에 반영됩니다. 저장된 모델 설정으로 새 학습을 시작할 때는 원본 피처를 초깃값으로 복사하며, 학습 탭에서 수정하거나 **원본 피처로 되돌리기**를 누를 수 있습니다. 추천 Trial과 기존 Study 재개에는 저장 당시의 피처 조건을 사용합니다. 모델 학습을 이어갈 때는 이전과 같은 조합을 선택합니다.

**같은 월별 학습셋에서 계절 피처의 효과를 비교하는 예시**입니다. 로컬 대시보드의 **워크플로우**에서 시작합니다. 월별 파일만 필요하면 **데이터 목록·생성 → 기간 선택**을 사용합니다.

1. 지역과 예측 시간 120분을 선택합니다. 학습·검증 기간을 정하고 **공통 피처 확인**을 누릅니다. 아래 예시 월은 통합 테스트용이며 실제 Drive에서는 필수 입력이 준비된 월을 고릅니다.
2. 월별 학습셋에 월·주말·계절을 포함합니다. **비교 · 모든 조합**에서 학습 범위에 세 묶음을 두고 **비교할 피처**로 계절만 지정합니다. 월과 주말은 두 실험에 모두 들어갑니다.
3. **실험 미리보기**에서 기준과 계절 추가 실험을 확인합니다. 120분은 0~30분, 30~60분, 60~120분에 대여·반납 모델을 하나씩 학습합니다. 지역당 2개 실험에 최종 모델 12개입니다. Optuna 5회를 켜면 최대 72회 학습합니다. 피처 하나의 영향만 확인할 때는 먼저 튜닝을 끄고 설정을 고정합니다.
4. **대기열에 등록**한 뒤 **이 PC의 대기열**에서 다른 지역의 대기 건도 확인하고 **대기열 실행**을 누릅니다. 같은 PC에서 지역을 바꿔도 순서는 유지됩니다. 실행기를 종료한 후 새로 등록한 작업은 다시 실행해야 합니다.
5. **실험별 성능 비교**에서 같은 지역·그룹의 점수와 기준 대비 개선율을 확인합니다. 모델 선정에는 검증 월을 쓰고 최종 평가는 선정에 사용하지 않은 이후 월로 진행합니다.

| 지역 | 예시 학습 → 검증 | 실행 전에 확인할 것 |
| --- | --- | --- |
| 서울 | 2024-05 → 2024-06 | 대여·반납 이력과 대여소 기준판. 자동 정제할 때는 해당 월의 원본을 확인합니다. 재고 점수는 시작·종료 정각의 관측 쌍이 있어야 표시됩니다. |
| 대전 | 2025-06 → 2025-07 | 전월 대여소 기준판과 120분 정답을 준비합니다. 예시는 정책 A의 사전 생성 정답을 사용합니다. [지역별 분할](src/ai_backend/features/daejeon_periods.py)에 따라 학습은 2025-06까지, 검증·튜닝은 2025-07~12입니다. |

### 학습 전 예상 메모리

**학습** 탭에서 학습 월과 검증 기간을 정하거나 **워크플로우**에서 실험을 미리 봅니다. **학습 전 예상 메모리**의 새로고침 버튼은 현재 PC의 RAM과 임시 디스크 여유를 다시 확인합니다. 아직 월별 파일이 없는 워크플로우는 생성·품질 확인 후 학습 또는 튜닝 직전의 값을 로컬 실행 기록에 남깁니다.

- [예상량 계산](src/ai_backend/training/resource_estimate.py)은 각 타깃의 학습 월별 유효 행 수를 합산하고 가장 큰 타깃과 가장 넓은 피처 조합을 사용합니다. 품질표 기준 행 수에는 기간 경계에서 제외할 표본이 포함될 수 있습니다. 품질표가 없는 구버전은 두 Parquet 파일의 행 수 중 작은 값으로 상한을 잡습니다. 필수 품질표가 누락되거나 판본이 다르면 숫자를 표시하지 않습니다.
- 입력 환산량은 행당 피처마다 4바이트, 정답 4바이트(Random Forest 8바이트), 대전 정책 C는 가중치 4바이트를 더합니다. 검증 월은 검증 사본의 디스크 사용량에만 포함합니다. 학습은 순차 실행하므로 모델 수·조합 수·Trial 수를 곱하지 않습니다.
- 입력 환산량은 실제 최대 RAM을 보장하지 않습니다. LightGBM과 Random Forest의 메모리맵은 디스크도 사용합니다. 임시 공간에는 검증 사본과 해당 메모리맵만 반영하므로 DuckDB 작업 파일, 월별 결합 캐시, CatBoost TSV를 위한 여유를 남겨 둡니다.
- CatBoost는 해당 지역 모델 폴더의 최근 진단 로그 5개(파일당 8 MiB 이하)에서 열 수가 같고 행 수 차이가 ±20% 이내인 완료 워커의 최대 관측 RSS를 함께 표시합니다. 피처 종류와 설정이 다를 수 있고 표본 사이의 순간 최대치는 더 높을 수 있습니다.
- 입력 환산량과 유사 워커 관측값 중 큰 값이 현재 가용 RAM의 50% 이상이면 주의, 100% 이상이면 부족 위험을 표시합니다. 이 기준은 안내용입니다. 경고가 뜨면 학습 월이나 선택 피처 수를 줄이거나 임시 저장 위치를 바꾸고 재확인합니다. 기존 학습 시작 조건과 실제 디스크 검사는 유지합니다.

### 무엇을 다시 만들고 무엇을 공유하나요?

| 상황 | 처리 방법 |
| --- | --- |
| 같은 학습셋에서 계절을 넣고 빼기 | 월별 파일을 재사용합니다. 각 모델의 실제 입력은 모델 명세의 `training_features`와 `feature_columns`로 확인합니다. 선택 목록 생략은 전체 열, 빈 목록은 필수 입력만 뜻합니다. |
| 새 피처가 일부 월에 없음 | 해당 월의 입력과 정제 상태를 확인합니다. 새 묶음이 필요한 경우 월별 학습셋에 먼저 포함하고 같은 판본으로 기준 실험도 다시 실행합니다. |
| 반복 실행의 메모리와 디스크 | 대기열은 한 번에 한 실험을 학습합니다. 같은 분할에서 재사용할 열을 임시 Parquet에 모으고 파일 버전과 열을 확인합니다. 분할이 바뀌거나 실행기가 종료되면 임시 캐시를 정리합니다. |
| 다른 PC에서 결과 확인 | **성능 검증 → 실험 그룹**에서 공유 모델을 조회합니다. 공유 대상은 게시 가능한 학습셋·모델·실행 이력과 완료된 Study 요약입니다. 대기열 DB, 진행 중인 Study와 워크플로우 비교표는 실행 PC에서 관리합니다. |
| 모델 기록 확인 필요 | 대기열의 지역·실험 ID·그룹 ID와 모델 및 지표 파일을 대조합니다. 서로 다른 실험의 파일을 섞지 않습니다. 그룹 정보가 없는 이전 모델은 기존 실행 ID와 데이터 검사를 유지합니다. |

[화면 검수](Design.md#v3-서울대전-통합-검수) · [CLI와 중단 복구](#v3-대기열-cli) · [통합 테스트](#v3-통합-검증)

## 작업을 시작하기 전에

1. `git status -sb`, `git log -1 --oneline`으로 브랜치와 기존 변경을 확인합니다. 파일이 로컬에만 있는지 확인할 때는 `git ls-files -- <경로>`를 사용합니다. 개인 PC의 미커밋 파일이나 열린 PR의 기능을 팀원 환경에 이미 배포된 것으로 가정하지 않습니다.
2. [폴더 구조](docs/structure.md#폴더-구조)에서 담당 모듈을 찾고, 아래 표에서 해당 기능의 코드와 테스트를 함께 읽습니다. 학습 화면을 바꿀 때는 [Design.md](Design.md)의 화면 전환과 검수 시나리오도 확인합니다. 시안의 수치와 지원 범위는 예시입니다.
3. 서울은 [seoul.md](seoul.md), 대전은 [daejeon.md](daejeon.md)에서 데이터 기간과 누락을 확인합니다. 강화학습·정책 실험은 해당 브랜치의 `RF.md`에서 가정과 미해결 문제를 확인합니다. 과거의 대전 보류 기록은 당시 구현 상태입니다. **두 지역 모두 지도학습·강화학습 대상**이며, 실제 지원 여부는 현재 브랜치의 화면·코드·테스트와 실자료 실행 기록으로 확인합니다. 기록이 없으면 지역별 등록 설정, 파일 스키마와 생성 당시 `manifest.json`을 대조합니다.
   강화학습 작업은 [설계 요약](docs/reinforcement/README.md)에서 담당 단계와 [커밋별 선행 작업·완료 기준](docs/reinforcement/implementation-plan.md)을 확인합니다. 설계 변경은 [결정표](docs/reinforcement/design.md#설계-결정표), 실험 조건·측정값은 [실험 기록](docs/reinforcement/experiments.md), 변경 내역과 남은 문제는 [개발 이력](docs/reinforcement/RF.md)과 [RF.md](RF.md)의 관련 절·이력에 남깁니다. 계획 번호와 기존 개발 단계 번호를 구분하고, 구현 및 실자료 검증 상태를 따로 표기합니다.
4. 기능을 넘길 때는 **현재 동작, 변경한 동작, 아직 지원하지 않는 범위**를 구분합니다. 저장소 소개와 빠른 시작은 README, 실행법과 설정은 [실행 명령](docs/cli.md)에서 연결한 주제별 문서, 학습 화면의 주요 조작은 Design.md, 팀 공통 규칙과 확장 지점은 이 문서에 반영합니다.

## 플랫폼 구조와 실행 흐름

아래는 팀이 관리할 전체 흐름입니다. 지도학습 모델과 재배치 정책은 각각 검증하고, 서비스에 함께 적용할 버전을 기록합니다.

```text
원본 수집·등록 → 정제·집계 → 월별 피처와 정답 생성 → 품질 검사
    → 학습 월 선택 → 기본 설정·사용자 설정 또는 Optuna 탐색
    → 지역별 지도학습 모델 C 학습·검증 → 예측 모델 선정 → 이후 월로 독립 테스트
    → 선정한 예측기를 공통 시뮬레이션 엔진에 연결 → 지역별 강화학습
    → 규칙 정책과 비교 → 정책 선정 → 독립 기간 검증 → 서비스 API 연동·시연
```

### 예측·정책·시뮬레이션의 경계

- **지도학습**은 지역 내 여러 대여소를 함께 학습합니다. 과거 56일 평균 기준선과 같은 표본에서 예측 오차와 표본 확보율을 비교합니다. 정책 학습에는 각 시점에 알 수 있는 예측만 사용하고, 과거 평균 예측기를 사용한 실험은 실제 모델을 연결한 실험과 구분해 기록합니다.
- **강화학습**은 마일리지 지급을 결정하고, 양 지역 운영 목표인 공동 정책 F는 트럭 개입률도 결정합니다. 차량별 수거·배치량, 방문 순서와 경로는 FieldOps 배차 규칙이 정합니다.
- **학습·검증·시연**은 같은 재고·시민 반응·지급·배차 계산을 사용합니다. 학습 반복 중에는 지도 렌더링, 운영 DB 변경, 외부 API 호출을 제외합니다. 지도는 별도 검증 실행에서 저장한 사건과 이동 경로를 재생합니다.
- **정책 비교**는 같은 지역 안에서 평가 기간, 초기 재고, 이용 요청과 난수 시드를 맞추고 비교할 요소만 바꿉니다. 최종 평가는 예측기와 정책의 학습·튜닝·선정에 쓰지 않은 기간에 수행합니다. 대여·반납 실패율, 고갈·과잉 시간, 지급액과 차량 운행 비용을 함께 봅니다. 추정한 재고·트럭 개입량과 모의 효과는 실측과 구분합니다. 데이터·예측기·정책 버전, 예산, 시드와 결과 위치를 남겨 다른 PC에서도 재현할 수 있게 합니다.

### 지도학습 실행 기준

- **입력 단위**는 대여소 한 곳과 예측 기준 시각 하나입니다. 예를 들어 07:10 행의 첫 구간은 07:10 이상 07:40 미만, 둘째 구간은 07:40 이상 08:10 미만입니다. 두 구간의 실제 이용량은 정답에만 쓰고 피처에는 07:10까지 알 수 있었던 값만 씁니다.
- **모델 단위**는 여러 대여소를 함께 학습하는 구간별 대여·반납 회귀 모델입니다. [PredictionHorizon](src/ai_backend/training/prediction_horizons.py)의 `targets`, `model_labels`, `model_count`를 사용합니다. `max_minutes`는 30·60·120 중 하나이며 없는 기존 기록은 60분입니다. 누적 예측은 행별로 같은 방향의 구간을 합친 뒤 실적과 비교합니다. 정각 재고는 시작 재고에 반납을 더하고 대여를 뺀 값으로 60·120분 뒤를 평가합니다.
- **저장과 재개**는 [ModelArtifacts](src/ai_backend/training/model_artifacts.py)를 사용합니다. 새 설정이 모델 결과에 영향을 주면 재개 조건에 포함하고, 완료 기록과 체크섬 검증을 유지합니다. 임시 폴더는 게시하지 않습니다. 경로는 `horizon.dataset_root`로 결정하고 대전은 그 아래 지역 경로를 사용합니다. 새 120분 학습셋은 `horizon-120m-v2/`, 대전의 120분 정답 원본은 `model_c_recorded_v1_120m-v2/`에 둡니다. 60~120분은 10분 실적 6칸이 모두 유효해야 합니다. 이전 8개 모델 데이터를 새 경로로 옮기지 않습니다. 예측 시간을 늘릴 때 `tests/test_prediction_horizons.py`, `test_extended_workflow.py`, `test_drive_worker.py`, `test_daejeon_monthly_dc.py`를 함께 확인합니다.
- **실행 경로**는 [NiceGUI 대시보드](src/ai_backend/ui/dashboard.py)에서 확인합니다. 학습 탭의 일반 학습은 `train_model_c`를 호출합니다. 월별 통합 실행과 튜닝은 [Prefect 흐름](src/ai_backend/flows/)에서 순서와 재시도를 관리합니다. 공통 계산과 검증은 Python 모듈에 두고 화면과 CLI에서 재사용합니다.
- **자동 수집 현황**은 실시간 원본 확보 여부를 확인하는 기능입니다. 수집 완료와 월별 학습 입력 준비 여부는 별도로 판정합니다. [서울 시뮬레이션](src/ai_backend/simulation/)은 운행 이력 재생과 정책 비교를 담당하며, 모의 정책 효과와 실측 예측 오차를 구분합니다.

### 변경할 기능별 코드와 검증

아래 모듈 경로는 `src/ai_backend/`, 테스트 경로는 `tests/` 기준입니다. 같은 폴더의 파일은 첫 파일에만 폴더명을 적었습니다. 예를 들어 피처를 추가했다면 `uv run --locked pytest -q tests/test_monthly_feature_selection.py`로 관련 동작부터 확인합니다.

| 작업 | 먼저 확인할 코드 | 확인할 동작과 대표 테스트 |
| --- | --- | --- |
| 자동 수집·현황 | `collection/sources.py`, `realtime.py`, `audit.py`, 저장소의 `.github/workflows/` | 지역·회차 경계, 누락과 조회 오류 구분. `test_realtime_collection.py`, `test_collection_audit.py` |
| 새 원본·정제 표 | `preprocessing/`, `config/datasets.toml`, `features/registry.py`, `features/dataset_catalog.py` | 한글 목록에 같은 표가 한 번만 나오고 키·단위·수록 기간이 맞는지 확인. `test_monthly_feature_selection.py`와 해당 정제 테스트 |
| 지역 추가 | `features/regions.py`, `registry.py`, `ui/data_workspace.py` | 지역 전환 시 다른 지역의 파일·선택값이 섞이지 않는지 확인. `test_monthly_feature_selection.py`를 참고해 지역별 사례 추가 |
| 피처·정답 | `features/monthly_inputs.py`, `features/build_monthly_dataset.py`, `training/build_targets.py` | 화면에서 선택한 열이 실제 출력에 있는지, 시각 경계·결측·중복 처리가 맞는지 확인. `test_monthly_feature_selection.py` |
| 알고리즘·튜닝 | `training/training_settings.py`, `train_model_c.py`, `tuning_space.py`, `model_catalog.py`, `evaluate_model_c.py` | 작은 데이터로 구간별 모델을 저장하고 다시 읽어 예측과 설정을 대조. `test_model_c_training.py`, `test_tuning_space.py` |
| 평가지표·모델 비교 | `training/model_c_metrics.py`, `flow_errors.py`, `inventory_benchmarks.py`, `ui/model_c_results.py` | 지표의 대상·단위·표본 수, 이전 결과 호환, 독립 테스트 월 분리. `test_model_c_metrics.py`, `test_evaluation_periods.py`, `test_model_evaluation_ui.py` |
| 서울 Q04 고정 표본 | `training/q04.py`, `training/q04_scoring.py`, `training/q04_sharing.py`, `ui/q04.py` | 정각 재고와 T01 실측 키의 독립성, 월 경계, 기준판 교체, 파일 변조, 모델별 예측률과 공통 점수, Drive 왕복·공유 제한·기존 결과 보존. `test_q04.py` |
| 실행 이력·공유·재시도 | `flows/training_pipeline.py`, `flows/workflow_state.py`, `training/run_history.py`, `features/dataset_sharing.py` | 실패한 단계부터 재개하고 기존 결과를 보존하는지 확인. `test_training_workflow.py`, `test_dataset_sharing.py`, `test_study_sharing.py` |
| 화면·탭 추가 | `ui/dashboard.py`에서 탭을 연결하고 해당 화면의 상태와 이벤트는 `ui/`의 개별 모듈에 둡니다. | 빈 목록, 실행 중 중복 클릭, 실패 후 재시도, 새로고침을 확인. `test_training_settings_ui.py`, `test_simulation_workspace.py` 참고 |
| 지도·정책 시뮬레이션 | `simulation/seoul.py`, `simulation/policies.py`, `ui/simulation_workspace.py` | 같은 날짜·수요로 정책을 비교하고 동시 반납과 재대여 순서를 확인. `test_seoul_simulation.py` |
| [A~G 검증과 재생](docs/rebalancing/dashboard.md#ag-하루-검증과-저장-결과-재생) | `rebalancing/evaluation/scenarios.py`, `validation.py`, `recording.py`, `ui/scenario_workspace.py`, `ui/replay_map.js` | 일괄 실험과 `PRESETS`를 공유하고 기록은 검증에만 연결합니다. `rebalancing/test_recording.py`, `test_simulation_workspace.py`에서 시간순 복원·중단·변조·오프라인 재생을 확인합니다. |
| [비교·판정](docs/rebalancing/dashboard.md#두-지도-비교와-시연-판정) | `rebalancing/evaluation/replay_comparison.py`, `comparison.py`, `holdout.py`, `rebalancing/experiments.py`, `ui/replay_compare.py` | 두 지도는 같은 조건의 하루 기록을 사용하고 판정은 일괄 결과에서 읽습니다. `rebalancing/test_replay_comparison.py`에서 분모와 재시도, 판본 불일치, 최종 시험 중단·재사용 차단을 임시 폴더로 검증합니다. 실제 시험일은 검수에 사용하지 않습니다. |
| [서울 전역 재배치 실험](docs/rebalancing/README.md) | `rebalancing/contracts/`, `rebalancing/engine/`, `rebalancing/adapters/seoul.py` | 엔진은 표준 라이브러리로만 실행합니다. 미등록 지점과 실제 외부 유출입을 구분하고 이동·보류·센터·트럭 수량까지 검사합니다. `tests/rebalancing/`의 계약·엔진·서울 입력·보존 테스트를 함께 실행합니다. |
| [서울 하루 성능 측정](docs/rebalancing/README.md#하루-실행과-성능-측정) | `rebalancing/benchmark.py`, `rebalancing/evaluation/` | 같은 입력으로 두 시나리오를 실행합니다. 합성 권역과 배차 가정을 명시하고 정각 실측 평가는 별도로 계산합니다. `tests/rebalancing/test_benchmark.py`, `test_seoul_inputs.py`로 확인합니다. |
| [FieldOps 작업량 계획](docs/rebalancing/README.md#fieldops-전체-계획과-부분-갱신) | `rebalancing/fieldops/goals.py`, `planning.py` | 2시간 기준과 10분 목표의 유효 시각, 기배정 잔량, 작업 중·도착 임박 보호와 고장 회수를 `tests/rebalancing/test_fieldops.py`에서 확인합니다. 확정 작업은 완료 시점에만 재고에 반영합니다. |
| [OR-Tools 차량 배차](docs/rebalancing/README.md#or-tools-차량-배차와-사건) | `rebalancing/fieldops/routing.py`, `vehicles.py`, `rebalancing/evaluation/fleet.py` | 배차 구현에서만 OR-Tools를 불러옵니다. `tests/rebalancing/test_vehicle_routing.py`의 T01~T06과 복수 차량, 센터 복귀, 작업 중 보호, 거리·실패 경계를 확인합니다. `--ortools` 보고서에서 차량별 적재, 수량 보존 및 센터별 미배정을 대조합니다. |
| [시민 대여·반납 선택](docs/rebalancing/README.md#시민-대여반납-선택과-마일리지-반응) | `rebalancing/engine/citizens.py`, `balance.py`, `events.py`, `rebalancing/evaluation/day.py` | 제안·수락·도착 시 거래·지급 승인을 구분합니다. 정책 비교 시 같은 날짜·이용 ID·방향·시드와 무상 재탐색 조건을 유지합니다. `tests/rebalancing/test_citizens.py`로 원래 사건 대체, 재고 경합, 자정 경계와 수량 보존을 확인합니다. |
| [마일리지 승인과 한도](docs/rebalancing/README.md#마일리지-승인과-한도) | `rebalancing/engine/mileage.py`, `core.py`, `rebalancing/evaluation/day.py` | 시나리오마다 새 원장을 만들고 센터 전체에서 공유합니다. 실제 거래 시점의 승인액만 비용으로 합산합니다. 개인별 원장은 로컬에 두고 집계만 보고합니다. `tests/rebalancing/test_mileage.py`로 중복·개인 한도·공동 예산·월 경계·복원을 확인합니다. |
| [비교 정책과 보상](docs/rebalancing/README.md#비교-정책과-보상) | `rebalancing/policies.py`, `engine/rewards.py`, `evaluation/fleet.py` | 같은 수요·재고·권역·시드에서 비교합니다. `tests/rebalancing/test_rewards.py`에서 첫 실패와 재탐색, 구간별 우회 시간, 센터 귀속과 손계산을 대조합니다. 차량 거리 검증은 `test_vehicle_routing.py`에 둡니다. 기준이 유효한 대여소·분과 불균형 항 제외 점수도 보고합니다. |
| [가변 관측·공동 행동](docs/rebalancing/README.md#가변-대여소-관측과-공동-행동) | `rebalancing/observations.py`, `joint_policy.py`, `fieldops/vehicles.py` | 정책에 결정 시각 이후의 사건을 노출하지 않습니다. 점수 계산만 나누고 전역 행동을 한 번에 확정합니다. `tests/rebalancing/test_joint_policy.py`로 비활성·신규 지점, 센터 연결, 입력 순서·묶음 크기 변경, 행동 제한과 확정 경로 잔량을 대조합니다. |
| [Gymnasium 환경](docs/rebalancing/README.md#gymnasium-환경) | `rebalancing/gym_env.py`, `evaluation/fleet.py` | 강화학습 의존성은 uv의 선택 그룹 `rl`에서 관리합니다. 엔진이나 기본 화면이 Gymnasium을 직접 가져오지 않도록 합니다. `uv run --locked --group rl pytest -q tests/rebalancing/test_gym_env.py`로 E/F 환경 검사, 초기화, 마스크, 144단계 종료와 조기 중단을 확인합니다. |
| [마일리지 모델 E](docs/rebalancing/README.md#모델-e-학습) | `rebalancing/mileage_model.py`, `mileage_training.py` | 학습일만 표준화에 사용합니다. 서울 보상은 한 시각에 한 번 계산하고 PPO 확률비는 활성 지점별로 제한합니다. `uv run --locked --group rl pytest -q tests/rebalancing/test_mileage_training.py`로 가중치 변화, 동일 시드, 종료 경계, 마스크와 차량 위임(`intervention=None`)을 확인합니다. |
| [공동 모델 F](docs/rebalancing/README.md#모델-f-학습) | `rebalancing/mileage_model.py`, `mileage_training.py`, `fieldops/workload.py` | 현재 `train_joint`는 9개 행동의 마스크를 수집·학습·추론에서 공유합니다. [신규 행동표](docs/reinforcement/action.md)의 15개 출력은 판본을 분리합니다. `test_mileage_training.py`로 적정 재고와 센터별 집계를, `test_vehicle_routing.py`로 긴급 작업, 이전 방문 유지와 부분 완료를 검사합니다. 정책 요청량, 신규 배정량, 성공한 상하차량을 구분하고 [RF.md](RF.md)에 결정사항과 미해결 문제를 갱신합니다. |
| [정책 저장과 재개](docs/rebalancing/README.md#정책-저장과-재개) | `rebalancing/policy_checkpoints.py`, `mileage_training.py`, `gym_env.py` | 관측·행동이나 보상 규칙을 변경하면 저장 명세와 입력 검사를 함께 확인합니다. `test_policy_checkpoints.py`에서 날짜 경계 및 도중 재개, 연속 실행과의 일치, 손상·판본 변경 거부, 동일 추론을 검사합니다. `data/rebalancing_runs/`는 로컬 전용입니다. |
| [강화학습 관리 화면](docs/rebalancing/dashboard.md#서울-강화학습-관리) | `ui/rl_workspace.py`, `rl_training.py`, `rl_runs.py`, `training_job.py` | 학습 실행은 기존 `TrainingJob`과 공유하고 `rl` 의존성은 작업 중에만 읽습니다. `tests/test_rl_workspace.py`로 중복 실행, 적용 지점·결측률, 저장 후 중단과 재개를 확인합니다. 화면 변경은 `Design.md`, 실험과 가정은 `RF.md`에 남깁니다. |
| [서울 A~G 검증](docs/rebalancing/README.md#서울-ag-일괄-검증) | `rebalancing/experiments.py`, `evaluation/scenarios.py`, `supervised.py`, `comparison.py` | `tests/rebalancing/test_experiments.py`로 E·F 입력과 날짜 분리, G의 5분 중간 점검, 첫 실패와 재탐색 분리, 0분모, 일 예산과 지점 피해를 확인합니다. 정책 선정은 검증일만 사용하고 시험일은 남겨 둡니다. |
| [API 장애와 FieldOps 대조](docs/rebalancing/api-check.md) | `api/probe.py`, `api/benchmark.py`, `Dockerfile.api` | Prediction 대역의 재시도·미발행·만료는 `tests/test_prediction_probe.py`, 공통 입력의 필요량·배정량은 `tests/rebalancing/test_fieldops_contract.py`로 검사합니다. 로컬 배차 시간과 실제 Java 서비스 검증 결과는 구분합니다. |
| [지자체 통합 API 계약](docs/deployment.md#지자체-통합-api-계약) | `api/main.py`, `prediction_input.py`, `prediction_output.py` | ID를 문자열로 보존하고 배열 위치로 대여소를 결합하지 않습니다. `tests/test_prediction_api.py`에서 명세 예시, 두 계획 유형, 소속·순번·유효 기간과 0대·미수신·미지급을 구분합니다. 실제 추론은 `create_app`에 연결합니다. |
| [서울 전체 계획](docs/deployment.md#서울-full_plan-로컬-검증)과 [목표 갱신](docs/deployment.md#truck_targets-요청) | `api/full_plan.py`, `api/prediction_input.py`, `api/seoul.py`, `rebalancing/evaluation/supervised.py` | 예측은 지자체·날짜별로 구분합니다. 공동 정책은 서울 검증 지점·센터 조합과 `observations.inactive_reason`을 확인합니다. 갱신은 `currentPlan`의 ID와 기준을 유지하고 모든 정책 지원 지점의 목표를 돌려줍니다. `tests/test_full_plan.py`로 복구·만료·현황 누락·차량 0대, `tests/rebalancing/test_experiments.py`로 A~G 기본 시각을 확인합니다. |
| [서울 과거 평균](docs/rebalancing/README.md#예측기-선택) | `rebalancing/adapters/seoul_average.py`, `api/seoul.py`, `ui/rl_training.py` | 계산이 바뀌면 `AVERAGE_VERSION`을 갱신합니다. `tests/rebalancing/test_predictors.py`로 표본 가중치, 0건과 미관측, 월말과 예측기 선택을 검사합니다. 모형 로딩 실패 시 예측기를 임의로 바꾸지 않습니다. |
| 시뮬레이션 수요 예측 | `rebalancing/predictors.py`, `rebalancing/adapters/seoul_average.py`, `preprocessing/rental_profile.py` | `DemandPredictor`에 맞춰 구간별 수요를 반환합니다. 적용 월 이전 자료만 사용하고 누락과 관측 0건을 구분합니다. `rebalancing/test_predictors.py`와 `test_monthly_feature_selection.py`의 평소 이용량 테스트를 확인합니다. |
| 적정 재고와 실적 갱신 | `rebalancing/engine/inventory.py`, `rebalancing/engine/network.py`, `rebalancing/contracts/state.py` | 2시간 재고 기준과 10분 재고 전망을 구분합니다. 실제 모의 운행에 성공한 시민의 대여·반납만 최근 실적에 넣습니다. `rebalancing/test_inventory.py`, `rebalancing/test_seoul_inputs.py`에서 계획 만료·자정·결측을 검사합니다. |

### 재배치 강화학습 지역 추가

**기존 일 예산 실험** · 도시 일 예산은 `engine/mileage.py`의 `experiment_limits`를 통해 학습과 검증에 적용합니다. `PolicyInput.budget`은 결정 직전 시점의 공통 잔액이며 센터별 분할액이 아닙니다. 새 지역에 적용할 예산을 별도 검토하고 잔액 부족 시 E·F의 마일리지 행동만 제한되는지, KST 자정에 새 일 예산이 복원되는지 확인합니다.

**다음 판본의 지급 심사** · [⑧ 마일리지 설계](docs/reinforcement/design.md#마일리지-지급-조건과-승인-정책)를 따릅니다. 개인 누계와 지자체 월 예산은 지급 원장에서 관리하고 규칙 정책·신경망 입력·행동 마스크에 노출하지 않습니다. 기존 일 예산 실험과 구분해 기록합니다.

시민 반납 상한은 `CityDay.return_limit`에서 정합니다. 서울은 상한 없음, 공통 엔진은 거치대 수의 100%가 기본입니다. 대여소의 `capacity`를 수정하면 트럭 하차와 적정 재고 판단도 바뀌므로 두 설정을 분리합니다. 상한 변경 시 최초 반납, 시민 우회·재탐색, 트럭 하차, 수량 보존과 이전 재생 기록의 비교 검사를 함께 실행하세요.

[지역 등록부](src/ai_backend/rebalancing/regions.py)는 보유 데이터 목록과 독립적입니다. 지역별 어댑터에서 공유 루트와 날짜를 받아 `CityDay`와 과거 평균 예측기를 구성하세요. 대여소 ID를 문자열로 유지하고, 자정 재고와 전날 출발 운행, 누락·제외 기준을 [RF.md](RF.md)에 기록합니다. 지역별 입력·예측기 판본과 모의 센터 수를 명시하고, 모델 C 경로는 해당 지역의 120분 입력을 검증한 뒤 연결합니다.

학습·검증·시험 기록은 `Region.directory`와 `Region.run_path`로 구분합니다. 새 지역을 등록하기 전에 `tests/rebalancing/test_regional_rl.py`에서 합성 입력과 실제 지원 여부 검사를 구분하고, 같은 실행 ID의 격리, 지역 불일치 거부, 날짜별 자전거 수량 보존을 확인합니다. 지도와 서비스 API 지원은 따로 확인합니다.

### 팀 공유 범위와 확장 방향

공유 경로를 추가할 때 [저장소 전환 기준](docs/storage-layout.md)을 확인합니다. 지역별 저장 위치는 `core.paths.RegionPaths`, 기존 등록 키의 파일 조회는 `storage.inputs.input_path`, 상대 경로와 연결 폴더 검사는 `storage.filesystem.FileStore`를 사용합니다. 공유 루트에는 항상 `bike-ai`를 넘깁니다. 폴더를 실제로 이동하거나 정제본의 원본 해시를 다시 쓰지 않고 임시 Drive에서 두 구조를 검증합니다. 경로 변경 시 `tests/test_storage_layout.py`와 `tests/test_dataset_sharing.py`를 함께 실행합니다.

| 위치 | 관리할 내용 |
| --- | --- |
| GitHub | 공통 Python 코드, 기본 등록 설정, 화면, 테스트, 문서. 새로운 계산·결합 방식은 이를 지원하는 코드도 함께 배포합니다. |
| 공유 Drive의 `bike-ai/` | 공유 가능한 원본·정제 표, 지역별 사용자 피처 정의, 월별 학습셋, 모델과 실험 결과. 팀원 PC마다 다른 절대 경로는 공유 설정에 넣지 않습니다. |
| 프로젝트의 로컬 `data/` 및 `.env` | 작업 파일, MLflow 추적 DB, 실행 중인 Optuna Study, 로컬 전용 데이터와 산출물은 `data/`에 둡니다. 실행자 설정과 인증 정보는 `.env`에서 읽습니다. |

**목록과 학습 연결을 따로 확인합니다.** 자료가 한글 이름으로 묶여도 월별 입력 판정과 피처 생성 코드가 지원해야 학습에 쓸 수 있습니다. 현재 브랜치에 `features/drive_catalog.py`가 있으면 `regions/<지역>/config/catalog.json`의 목록·그룹과 로컬 등록 정보를 함께 확인합니다. 사용자 피처의 실행 정의는 `regions/<지역>/config/custom_features/`에서 읽습니다.

**공유 설정 확장 목표**는 한 PC에서 정리한 파일 묶음과 피처를 다른 PC에서도 새로고침으로 사용하는 것입니다. 결합 키, 공개 시차, 유효 기간을 설정으로 확장할 때는 지원하는 방식만 허용하고, 생성 당시 적용한 정의와 버전을 학습셋에 남깁니다. 예를 들어 공개 시차가 60분에서 120분으로 바뀌면 같은 이름의 이전 학습셋과 구분해야 합니다. 화면 표시만 바꾼 경우와 계산 결과가 바뀌는 경우를 나눠 검증합니다.

**지역별 화면 연결**은 `ui/dashboard.py`의 `update_policy_tabs`에서 관리합니다. 지도는 `ui/regional_map.py`의 `MAPS`, 강화학습과 검증은 `rebalancing/regions.py`에서 지원 지역을 확인합니다. 두 지역 모두 운행 재생과 정책 검증을 지원합니다. 대전은 `simulation/daejeon.py`에서 전월 기준판과 건별 ZIP을 읽습니다. `rebalancing/adapters/daejeon.py`의 `audit_day`로 10분 실적을 대조하고, 공통 엔진에 넘길 때는 자정 상태와 반납 규칙을 명시합니다. 타슈 입력 변경 시 `tests/test_tashu_replay.py`를 실행합니다.

**대전 정책 E**는 `load_experiment_day`에서 대여소별 모의 재고 5대·거치대 10개를 지정합니다. 모의 센터 1곳, 같은 예측기(과거 평균 B v2 또는 대전 120분 모델 C), 10분 규칙 배차를 공통으로 두고 B·C·E를 비교합니다. 이는 기존 연결 검증입니다. [⑭ 대전 설계](docs/reinforcement/daejeon/README.md)의 본 비교는 C·E입니다. 운영 목표 F는 대전 모델·근무표·API로 별도 검증하며 서울의 가중치와 실측 재고 판정을 이식하지 않습니다. 초기 조건·예측 방식 변경 시 입력·예측기 버전을 갱신하고 `tests/rebalancing/test_regional_rl.py`, `tests/test_regional_dashboard.py`, `tests/test_regional_replay.py`로 두 지역의 정책 선택과 기록 분리를 검증합니다.

두 지역의 정책 학습·검증에는 `rebalancing/experiment_settings.py`의 동일한 운영 조건과 보상 정의를 사용합니다. 모델 C는 당일 시민 반응과 무관한 피처로 한정하고 모델을 선정한 마지막 달 이후에 정책을 학습합니다. 예측기와 저장 형식을 바꾸면 `uv run --locked --group rl pytest -q tests/test_rl_model_bridge.py tests/test_regional_replay.py tests/rebalancing`으로 6개 회귀 모델 연결, 정책 재개, 하루 진단과 과거 기록 호환을 확인합니다.

**운행 재생**을 연결할 때는 `simulation/replay.py`의 `ReplaySource`에 해당 지역의 대여소 기준판과 하루 운행 조회 함수를 함께 등록합니다. 대여소 인덱스와 운행 출발·도착 ID의 자료형을 맞추고, 캐시는 공통 코드가 분리한 경로를 사용합니다. 기존 기간 비교 규칙과 실측 재고를 검증한 경우에만 `observations`를 연결합니다. 모델·검증 기록·비교 이력을 조회할 때 지역 ID를 명시하고, 미등록 지역에 서울 자료를 대신 표시하지 않습니다. 변경 후 `tests/test_regional_replay.py`, `tests/test_regional_dashboard.py`와 `tests/test_simulation_workspace.py`에서 지역별 재생·전환·재접속을 확인합니다.

**S3 이전**은 향후 검토 항목입니다. 저장소를 확장할 때는 상대 경로와 데이터 버전 규칙을 유지하고 파일 조회·게시를 계산 코드와 분리합니다.

### 고도 자료의 출처와 공유 범위

팀 공용 대여소 고도에는 [NASA SRTMGL1 V003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003)을 사용합니다. **NASA SRTM 원본 ZIP과 정제한 대여소별 고도는 팀 Google Drive에 저장할 수 있습니다.** 다른 입력에도 공유 제한이 없으면 이 피처를 포함한 학습셋·모델·튜닝·평가 결과도 공유할 수 있습니다. 팀원 PC에 국내 DEM 파일을 따로 준비할 필요가 없습니다.

- **출처 확인** — 원본과 정제본의 `manifest.json`에서 제품 ID `SRTMGL1.003`, 원본 타일과 대여소 기준판의 SHA-256을 확인합니다. 파일명이나 `elevation`이라는 단어만으로 공유 여부를 결정하지 않습니다. 출처가 불분명하면 게시 전에 원본을 확인합니다.
- **서울 학습 입력** — 등록 ID는 원본 `seoul_srtm_raw`, 정제본 `station_srtm`입니다. 선택 피처 `srtm_elevation`은 정제본의 `elevation_m`을 학습 열 `srtm_elevation_m`으로 연결합니다. 기준월·대여소 번호·적용 시작일이 일치하고 `elevation_status`가 `ok`인 값만 사용합니다. 결측은 `NULL`로 유지합니다.
- **기존 국내 DEM** — 국토지리정보원 DEM 원본과 파생값, 이를 사용한 기존 산출물은 계속 로컬 전용입니다. 팀 목록에는 이름과 설명만 공유합니다. NASA 자료와 섞인 경우에도 국내 DEM의 제한을 유지합니다. 공유용 결과가 필요하면 NASA 원본에서 다시 생성합니다.
- **게시 검증** — 원본이나 임시 사본에 적용된 `local_only`는 재시도·수동 게시에도 유지합니다. 공유 코드를 변경할 때는 임시 Drive에서 NASA 단독 자료의 게시·재조회와 국내 DEM 포함 자료의 게시 차단을 각각 검사합니다.

## 강화학습 장치 선택

서울 E·F와 대전 E는 **강화학습 → 학습 장치**에서 자동 감지, CPU, GPU(NVIDIA CUDA)를 선택합니다. 플랫폼을 구동하는 PC의 장치를 사용합니다. Windows·Linux에서 다음 명령 중 하나로 실행하세요. 두 그룹은 함께 설치하지 않습니다.

```powershell
# CPU 또는 CI
uv run --locked --group rl python -m ai_backend.ui.dashboard
# CUDA 13.2 빌드를 지원하는 NVIDIA 드라이버가 있는 PC
uv run --locked --group rl-cuda python -m ai_backend.ui.dashboard
```

자동 감지는 설치된 PyTorch로 CUDA 계산을 확인한 후 장치를 정합니다. CPU 그룹을 설치했다면 GPU가 장착돼 있어도 CPU로 실행됩니다. GPU를 직접 선택했는데 사용할 수 없으면 날짜별 입력을 읽기 전에 중단합니다. 실행 장치는 학습 현황과 저장 모델 상세에서 확인합니다. [학습과 재개 조건](docs/rebalancing/README.md#학습-장치)을 확인하세요.

## 시작하기

Python 3.13과 `uv`를 사용합니다. `$drive`에는 각 PC에서 접근 가능한 공유 Drive의 `bike-ai` 폴더를 지정합니다.

```powershell
uv sync --locked --python 3.13
$drive = Read-Host '공유 Drive의 bike-ai 폴더 경로'
uv run --locked python -m ai_backend.ui.dashboard --drive-root "$drive"
```

관리 화면은 기본적으로 [로컬 8080 포트](http://127.0.0.1:8080)에서 열립니다. `MODUTA_DRIVE_ROOT`로도 시작 경로를 지정할 수 있습니다.

## 수집과 Drive 보관

- 수집할 월의 기존 파일부터 확인합니다. 파일명과 폴더의 연월을 참고하고, 실제 날짜 범위와 누락 기간은 데이터의 시각 열이나 수집 기록으로 확인합니다.
- 원본은 `bike-ai/raw/`의 기존 데이터 유형 경로에 보관합니다. 원본 파일명과 형식을 보존하고, 수집 기록에 제공 기관, 데이터셋 이름 또는 ID, 요청 기간과 실제 수록 기간, 파일명을 남깁니다.
- 서울시 원본은 [대여·반납 이력](https://data.seoul.go.kr/dataList/OA-15182/A/1/datasetView.do), [정각 재고](https://data.seoul.go.kr/dataList/OA-22382/F/1/datasetView.do), [대여소 기준판](https://data.seoul.go.kr/dataList/OA-13252/F/1/datasetView.do), [문화행사](https://data.seoul.go.kr/dataList/OA-23041/S/1/datasetView.do)에서 확인합니다.
- 기상은 [기상청 초단기실황](https://data.kma.go.kr/data/rmt/rmtList.do?code=400&pgmNo=570)의 격자 자료를 사용합니다. 공휴일은 [특일 정보 API](https://www.data.go.kr/data/15012690/openapi.do)의 공휴일 응답을 프로젝트가 읽는 연 단위 JSON 형식으로 보관합니다. 버스·지하철 수집 범위와 출처는 Drive의 `raw/transit/seoul/metadata/`에서 확인합니다.
- 각 머신의 드라이브 문자, 인증 정보, 공유 데이터 파일과 모델 결과는 Git에 포함하지 않습니다. 서울 파이프라인 원본과 정제본은 Drive의 `raw/`, `processed/`를 사용합니다. 다른 지역의 보유 자료는 `regions/<지역>/`에서 조회하고, 로컬 작업 파일에는 Git에서 제외되는 `data/`를 사용합니다.

| 데이터 | Drive 원본 경로 | 코드가 읽거나 만드는 정제 경로 |
| --- | --- | --- |
| 따릉이 대여·반납 | `raw/bike/seoul/rental_history/` | `processed/bike/seoul/rental_10min/YYYY-MM.parquet` |
| 정각 재고 | `raw/bike/seoul/inventory_hourly/` | `processed/bike/seoul/inventory/YYYY-MM.parquet` |
| 대여소 기준판 | `raw/bike/seoul/station/` | `processed/bike/seoul/station/station_weather_grid_snapshots.csv` |
| 서울 대여소 고도 (NASA SRTM) | `raw/terrain/srtm/SRTMGL1.003/` | `processed/bike/seoul/station_elevation/srtm/station_elevation.parquet` |
| 대전 대여소 고도 (NASA SRTM) | `regions/daejeon/raw/terrain/srtm/SRTMGL1.003/` | `regions/daejeon/processed/bike/station_elevation/srtm/station_elevation.parquet` |
| 격자 날씨·강수형태 | `raw/weather/observation/`, `raw/weather/precipitation_type/` | `processed/weather/observation_hourly/`, `processed/weather/precipitation_type_hourly/` |
| 교통 승하차와 위치 | `raw/transit/seoul/` | `processed/bike/seoul/features/`의 `station_transit_map/`, `transit_hourly/`, `station_transit_hourly/` |
| 문화행사 | `raw/event/seoul/history/` | `processed/bike/seoul/features/station_events/YYYY/` |
| 공휴일 | `raw/calendar/holiday/YYYY.json` | 월별 학습셋 생성 시 원본 JSON 사용 |
| S-DoT 유동인구 | `raw/population/seoul/sdot/foot_traffic/`, `sensor_locations/` | `processed/population/seoul/sdot/station_foot_traffic/YYYY-MM/` |

## 새 데이터를 Drive에 보관하고 한글 목록·학습 피처로 연결하기

팀원이 “이 데이터를 추가해 줘”라고 요청하면 기존 [데이터 등록 파일](src/ai_backend/config/datasets.toml)과 Drive에서 같은 자료의 제공 기관·데이터셋 ID·경로를 먼저 찾습니다. 기존 자료에 기간만 추가하는 경우 같은 경로와 등록 ID를 이어 씁니다. 새 자료라면 아래 순서대로 처리합니다. **보유 데이터 한 항목은 같은 의미의 파일을 모은 표이고, 피처 한 묶음은 학습 시 함께 선택할 출력 열입니다.** 예를 들어 기존 ‘대여소 주변 시간 승하차’ 표 하나에서 ‘주변 버스 승하차’와 ‘주변 지하철 승하차’를 각각 선택할 수 있습니다.

### 1. 원본과 정제본의 경로 정하기

- 공유 루트는 각 PC의 `$drive` 또는 `MODUTA_DRIVE_ROOT`가 가리키는 `bike-ai`입니다. 서울 자료는 위 표의 `raw/`·`processed/` 관례를 우선하고, 다른 지역은 `regions/<지역 ID>/raw/`·`regions/<지역 ID>/processed/`를 사용합니다. 지역 ID는 [지역 경로 정의](src/ai_backend/features/regions.py)에서 확인합니다. 같은 자료를 서울 루트와 지역 폴더 양쪽에 복제하지 않습니다.
- `raw/`에는 제공 기관에서 받은 파일을 원래 이름·형식으로 보관합니다. `processed/`에는 키 정규화, 시간 변환, 공간 매핑, 집계 등 재현 가능한 처리를 마친 표를 보관합니다. 수집 기록에는 기관·원본 링크·요청 기간·실제 수록 기간·파일명을, 정제 기록에는 입력 파일·출력 키·단위·시간 기준·누락 구간을 남깁니다.
- **한 행의 의미, 키, 단위가 같은 파일을 같은 상대 경로 아래에 둡니다.** 월마다 받은 같은 표는 연도·월별로 분할해도 됩니다. 센서 관측, 센서 위치 기준판, 센서와 대여소의 매핑처럼 행의 의미가 다르면 폴더와 목록 항목도 나눕니다. [미등록 파일 탐색](src/ai_backend/features/dataset_catalog.py)은 마지막 폴더가 `YYYY`, `YYYY/MM`, `YYYY-MM`이면 날짜 부분을 떼고 같은 상위 경로의 파일을 묶습니다. 다른 디렉터리 구조를 쓰는 기존 자료는 그대로 두고 아래 경로 패턴으로 묶습니다.

### 2. 보유 데이터에서 경로 대신 한글 이름으로 표시하기

서울 팀 공용 자료는 [datasets.toml](src/ai_backend/config/datasets.toml)에 **원본과 정제본을 각각** `[sources.<고유 ID>]`로 등록합니다. `name`은 보유 데이터에 표시할 한글 이름, `kind`는 `원본` 또는 `정제`, `pattern`은 Drive 루트 기준 상대 경로, `description`은 한 행의 의미와 시간 기준입니다. 확인한 `source_url`, `keys`, `unit`을 추가하고, 정제 모듈이 있으면 `preprocess`에 모듈명을 적습니다. `coverage`는 [카탈로그 코드](src/ai_backend/features/dataset_catalog.py)가 지원하고 실제 파일 구조와 맞는 방식만 씁니다.

아래는 **경로와 스키마 예시**입니다. 새로 대기질 자료를 도입하고 측정소 관측을 대여소에 매핑했을 때의 등록 형태입니다. 실제 도입 시에는 내려받은 파일명·열 이름·단위를 확인해 작성합니다.

```toml
[sources.air_quality_hourly_source]
name = "서울 측정소 시간별 대기질 원본"
kind = "원본"
pattern = "raw/environment/seoul/air_quality/hourly/{year}/*.csv"
description = "측정소별 시간 관측값입니다. 측정 시각과 자료 공개 시각을 구분합니다."
unit = "측정소 × 관측 시각"

[sources.station_air_quality]
name = "대여소 주변 시간별 대기질"
kind = "정제"
pattern = "processed/environment/seoul/station_air_quality/{month}.parquet"
description = "각 대여소에 연결한 미세먼지·초미세먼지 농도(µg/m³)와 이용 가능 시각(KST)입니다."
keys = ["station_no", "available_at_kst"]
unit = "대여소 × 이용 가능 시각"
```

카탈로그는 조회할 때 `{year}`와 `{month}`를 와일드카드로 바꾸고 **한 패턴에 일치하는 파일 전체를 한 이름으로** 표시합니다. 월별 파일을 위해 등록 항목을 매달 추가할 필요가 없습니다. 패턴이 다른 표, 수집 기록, 임시 파일까지 잡거나 같은 파일이 두 항목에 잡히지 않는지 확인합니다. TOML은 프로세스 시작 때 읽으므로 변경한 코드를 받은 뒤 대시보드를 재시작합니다. 기존 패턴에 파일만 추가했다면 **목록 새로고침**으로 확인합니다.

서울 기본 등록은 `datasets.toml`을 사용합니다. 대전은 [등록 모듈](src/ai_backend/features/registry.py)에서 `config/daejeon.toml`과 공통 공휴일을 함께 읽습니다. 대전 자료 추가 시 기존 패턴과 한 행의 의미가 같은지 확인하고, 수집·검증 기록은 데이터 표와 분리합니다. 등록한 경로 밖의 새 표는 미등록으로 표시됩니다.

대전 월별 생성은 [대전 처리 모듈](src/ai_backend/features/daejeon_monthly.py)에서 전월 기준판·기록 기반 정답과 독립적으로 선택하는 16개 피처 묶음을 지원합니다. 달력·기상·평소 이용량은 [대전 보조 입력](src/ai_backend/features/daejeon_context.py), 최근 실적과 고도·SD·OD·DC는 대전 처리 모듈을 확인합니다. 대전 피처를 추가할 때 긴 경로용 단축 코드도 dataset_catalog.py에 등록하고 tests/test_daejeon_context.py에서 조합 복원을 검증합니다. 고도는 이웃의 직전 이용량 파일 없이도 사용할 수 있어야 합니다. 공유 카탈로그의 그룹을 추가할 때 실제 계산과 화면 선택도 연결하고 `tests/test_daejeon_catalog.py`와 `tests/test_daejeon_monthly_dc.py`로 검증합니다. 대전 출력은 예측 시간별 학습셋 루트 아래 `regions/daejeon/`에 분리합니다. 학습·성능 검증·워크플로우 탭은 서울과 대전을 지원합니다. 대전 워크플로우는 정제된 타슈 자료에서 시작하며, 요청과 실행 기록에 지역을 유지합니다. 변경 시 tests/test_regional_dashboard.py와 tests/test_regional_workflow.py로 전환·재개·공유 경로를 확인합니다. 대전의 월 선택은 features/daejeon_periods.py를 따르며 지역별 경로와 MLflow 실패 이력은 분리합니다. 지역을 확장할 때는 목록 조회, 월별 생성, 학습, 시뮬레이션 지원 여부를 각각 명시합니다.

대전의 평소 이용량 그룹은 [B 방식 정제](src/ai_backend/preprocessing/daejeon_profile_b.py)를 사용합니다. 정답 선택과 독립적으로 V4를 적용합니다. `profile_quality`는 10분 및 0~30·30~60·60~90·60~120분 구간에 대해 표본 수와 추정 칸 비율을 제공합니다. 신규 B v2 조합의 경로는 `features-dj3-`로 시작합니다. 기존 A 조합과 섞지 않고 월별 manifest의 `rental_profile.basis`와 내부 ID·V4 입력 판본을 검증합니다.

대전 정답 정책은 [정책 정의](src/ai_backend/training/daejeon_policy.py)와 [화면 설명](src/ai_backend/ui/daejeon_policy.py)을 함께 관리합니다. A는 기록 기반, B는 V4 추정 0건 포함, C는 B와 같은 표본에서 추정 구간만 가중치 0.5로 학습합니다. 정답 정책은 모델 C의 예측 시간별 2·4·6개 회귀 타깃과 구별합니다. 추정 칸 수와 가중치는 피처에서 제외하고 검증·테스트에는 가중치를 적용하지 않습니다. 규칙이나 가중치를 바꿀 때는 기존 산출물을 보존하고 정책 버전·저장 경로·실행 이력과 테스트를 함께 갱신합니다. 월별 생성과 Prefect에서 같은 정책을 사용하고 `tests/test_daejeon_target_policies.py`로 모델과 MLflow의 기록을 대조합니다.

### 3. 의미 단위로 학습 피처 등록하기

한 묶음에는 **같은 대상·사용 가능 시각·유효 기간을 가지고 함께 선택할 수치 열**을 넣습니다. 예를 들어 대여소별 시간 대기질의 `pm10`·`pm25`는 ‘대여소 주변 미세먼지 농도’ 한 묶음입니다. 측정소 좌표는 매핑 입력으로 관리합니다. 예측 시각 이후에 공개되는 일일 확정치는 시간 관측과 분리합니다. 제공 기관의 공개 시차나 적절한 유지 시간을 확인할 수 없으면 그 제약을 기록하고, 가용성이 확인된 입력부터 연결합니다.

| 자료의 형태 | 팀원 AI가 할 작업 |
| --- | --- |
| 이미 대여소별·격자별·전체 공통 수치 표이고 최신 유효값을 붙이면 되는 경우 | **사용자 피처**로 등록합니다. 미등록 항목은 화면의 **사용자 피처 만들기**를 사용할 수 있습니다. 한글 소스로 이미 등록된 항목에는 이 버튼이 표시되지 않으므로 아래 Python 등록 함수를 사용합니다. |
| 반경 내 시설 합계, 과거 같은 요일 평균, 여러 표의 시간·공간 결합 등이 필요한 경우 | [전처리 모듈](src/ai_backend/preprocessing/)에서 학습 가능한 표를 먼저 생성합니다. 팀 공용 기본 피처로 제공할 때는 TOML의 `[features.<ID>]`에 한글 `label`, 출력 `columns`, 입력 소스 ID 목록 `sources`를 선언하고 [월별 입력 판정](src/ai_backend/features/monthly_inputs.py)과 [실제 피처 생성](src/ai_backend/features/build_monthly_dataset.py)에 연결합니다. 화면에 새 기본 열의 한국어 설명이 필요하면 [열 의미 목록](src/ai_backend/ui/data_workspace.py)도 갱신합니다. 한 소스를 두 묶음으로 나누는 예시는 `features.bus`·`features.subway`, 정제부터 월별 입력까지 연결하는 예시는 `features.population_sdot`를 참고합니다. |

사용자 피처는 [CustomFeature와 register_custom_feature](src/ai_backend/features/custom_features.py)를 사용하면 웹에서 입력한 것과 같은 검사를 거쳐 Drive에 공유됩니다. 다음 예시는 위 정제본의 두 달을 한 묶음으로 등록합니다. 실행 환경의 `MODUTA_DRIVE_ROOT`와 실제 검증한 월을 사용합니다. 120분은 예시 데이터의 유지 시간 가정입니다.

```python
import os
from pathlib import Path

from ai_backend.features.custom_features import CustomFeature, register_custom_feature

drive = Path(os.environ["MODUTA_DRIVE_ROOT"])
months = ("2024-01", "2024-02")
recipe = CustomFeature(
    region="seoul",
    label="대여소 주변 미세먼지 농도",
    files=tuple(
        f"processed/environment/seoul/station_air_quality/{m}.parquet" for m in months
    ),
    scope="station",
    keys=("station_no",),
    available_column="available_at_kst",
    values=("pm10", "pm25"),
    max_age_minutes=120,
)
feature_id = register_custom_feature(drive, recipe)
```

- 파일은 같은 읽기 형식(UTF-8 CSV·CSV.GZ 계열 또는 Parquet)이어야 하고 지정한 열이 모든 파일에 있어야 합니다. `scope`는 대여소면 `station`과 대여소 번호 열 하나, 격자면 `grid`와 x·y 열 순서, 전체 공통이면 `common`과 빈 키 목록을 씁니다. 폴더명만으로 대여소나 격자 매핑이 생기지 않습니다.
- 시각 열은 예측에 **실제로 이용할 수 있었던 시각**입니다. 예측 시각 이하의 최신 값만 연결되고 최대 유지 시간(분)을 넘으면 `NULL`입니다. 동일 키·사용 가능 시각의 중복은 사전에 집계하거나 기준에 맞게 정정합니다. 관측된 0과 미관측을 구분합니다.
- 함수가 반환한 `custom_…`가 선택 ID이고, 정의는 `regions/<지역>/config/custom_features/<ID>.json`에 저장됩니다. 파일 목록은 **명시한 상대 경로**로 고정됩니다. 새 달 파일은 보유 목록에는 자동 포함될 수 있지만 기존 사용자 피처 정의에는 자동 추가되지 않습니다. 기간을 늘릴 때는 전체 대상 파일을 일정한 순서로 다시 등록하고 새 ID를 사용합니다. 기존 학습셋이 참조한 정의는 보존합니다.

### 4. 인계 전에 확인할 결과

1. **보유 데이터**에서 해당 지역의 원본·정제가 각 한글 항목으로 묶이는지(서울 등록 소스 기준), 파일 수·실제 예시 행·기간이 맞는지 확인합니다. 다른 해의 같은 자료와 이름이 비슷한 다른 표도 함께 대조합니다.
2. 실제 자료가 있는 서울 월 하나에서 **사용 가능 입력**의 한글 묶음을 선택해 작은 범위로 검증합니다. 생성된 `features.parquet`에서 출력 열·단위·대표 값을 원본과 대조하고, `station_no × prediction_at_kst` 중복, 공개 직전·직후 값, 만료 후 `NULL`을 확인합니다. `manifest.json`에서 피처 조합·입력 버전, `quality.json`에서 결측률을 확인합니다.
3. 코드 변경 시 [월별 피처 선택 테스트](tests/test_monthly_feature_selection.py)의 카탈로그 검색·월별 선택·사용자 피처 결합 사례를 참고해 관련 검사를 실행합니다. 인계 기록에는 **지역 / 원본·정제 상대 경로 / 보유 데이터 한글 이름 / 피처 이름과 ID / 실제 수록·검증 월 / 공개 시차·누락**을 남깁니다. 팀원은 같은 코드 버전과 공유 Drive를 사용해 새로고침한 뒤 같은 피처를 선택할 수 있습니다.

### 실시간 서울 대여이력

#### 수집기 롤백 전 점검과 인계

먼저 진행 중인 서울 대여이력 수집과 Drive 동기화가 끝났는지 확인합니다. 수집기를 되돌리기 전, 영향을 받는 **각 수집일(KST)** 에 대해 아래 둘 중 실제 운영 위치에 맞는 명령을 실행합니다. 예시의 12월 17일은 12월 16일 대여분을 보정한 날입니다. 서울시 API 요청이나 원본·상태 변경은 발생하지 않습니다.

```powershell
uv run --locked python -m ai_backend.collection.rental_rollback --day 2026-12-17 --drive-root "$realtimeDrive"
uv run --locked python -m ai_backend.collection.rental_rollback --day 2026-12-17 --output data/realtime
```

- `$realtimeDrive`는 `seoul/`과 `metadata/`가 있는 동기화된 `MoDuTa-Realtime` 루트입니다. 로컬에서 별도 상태 경로를 썼다면 같은 `--receipts`를 지정하세요. 로컬과 Drive 양쪽에 작업이 있다면 각각 확인하세요.
- 롤백 점검은 보고 완료 표시가 있어도 로컬 또는 Drive의 해당 보정본과 보완본에서 품질 정보를 다시 읽습니다. 월별 변환과 같은 기준으로 각 페이지의 대여 시간대·총건수와 실제 고유 거래 수를 검증합니다. 거래가 누락·중복되거나 품질 필드가 없거나 원본을 읽을 수 없거나 상태 표시와 실제 품질이 모순되면 `unknown`으로 남깁니다. 정기 수집의 경고 중복 방지 동작은 유지합니다.
- 종료 코드 0은 전날 24개 시간대에 남은 보완과 미확인 항목이 없다는 뜻입니다. 1은 인계할 항목이 있다는 뜻입니다. `issues`의 대여 시간대와 수집일, 실행 ID, 사용한 수집기 커밋, 담당자와 조치 결과를 함께 남기세요.
- `pending`은 `next_key`부터 `remaining`회까지 보완할 수 있습니다. 구버전은 기존 부분 보정본을 건너뛰므로 해당 수집일 안에 호환 버전으로 보완을 끝내거나 대여이력 수집기와 Actions만 호환 버전으로 유지하세요. 보완 후 다시 점검합니다.
- `missing_base`는 최초 보정본 미확보, `unknown`은 품질 미확인 또는 상태 불일치입니다. Drive 원본·실패 보고서·상태를 대조하세요. `exhausted`는 잔여 0회입니다. 날짜가 바뀌면 자동으로 이전 수집일을 보완하지 않습니다. 조회 가능한 누락분만 별도 복구하고 이미 소진했거나 복구할 수 없는 건은 미복구로 기록하세요. 원본과 최초 수신 시각은 보존합니다.
- 이 명령은 점검 결과를 반환합니다. 구버전으로 작업을 자동 이관하거나 Git 롤백 자체를 차단하지 않습니다. 변환기와 Pages 게시기는 새 품질 필드를 지원하는 버전을 유지합니다.

#### 실패 보고서와 보완 횟수 복원

전날 대여이력 보완본의 조회와 행 검증이 끝난 뒤 원본 폴더 생성·압축 저장·최종 파일 생성에 실패하면 해당 회차는 실패로 기록합니다. 이 경우 `retry_incomplete`를 남기고 보완 횟수를 차감하지 않습니다. 저장 권한과 여유 공간을 복구한 뒤 같은 수집일에 다시 실행하면 같은 보완 번호로 조회합니다. 원천 조회 자체가 실패하면 기존 재시도 한도를 적용합니다.

로컬에서 실패 보고서 저장이 실패해도 재시도를 모두 소진한 보완 번호는 상태 폴더의 `.local/`에 판본별로 기록합니다. 실행 자체는 실패로 끝나며 이 기록은 Drive에 게시하지 않습니다. 같은 수집일에 원본과 상태 폴더를 유지하고 새 요약 경로로 다시 실행하세요. 상태 기록까지 실패했다는 안내가 있으면 같은 번호가 재조회될 수 있으므로 직전 요약의 `failed_versions`와 대조하세요.

Actions는 부분 보정본이나 품질 확인 전인 보정본이 있으면 수집일(KST)의 `metadata/failures/rental_history/YYYY-MM-DD/*.json`과 `metadata/runs/rental_history/YYYY-MM-DD/*.json`을 `--prior` 아래에 내려받습니다. 전용 실패 보고서가 없으면 일반 실행 보고서의 `collection_summary`에서 같은 수집일과 판본의 소진 번호를 복원합니다. 로컬에서 동일한 복구를 하려면 같은 상대 경로를 유지하세요. 새 원본 폴더와 구분해 이전 보고서는 재게시하지 않습니다. 보고서 조회는 종류별 30초로 제한하며 일부만 받았을 때는 소진한 번호를 다시 조회할 수 있습니다. 새 시간대 수집은 계속합니다.

Drive에만 있는 보정본과 보완본은 `--immutable`로 게시한 경로를 판본으로 사용합니다. 같은 경로의 원본을 덮어쓰지 마세요. 로컬에 최초 보정본이 있으면 기존 파일 해시 기준을 유지합니다. 판본이 일치하고 재시도를 끝낸 실패만 같은 수집일에 복원합니다. 판본이 없는 구버전 실패 보고서만으로는 보완 횟수를 차감하지 않습니다.

`collection/rental_history.py`는 대여 시간별로 반복 조회합니다. 뒤 페이지가 `INFO-200`이면 첫 페이지를 한 번 재조회해 총건수를 확인합니다. 이미 읽은 행 수 이하로 줄었을 때만 앞선 거래를 보존하고 총건수 변동으로 기록합니다. 해당 페이지가 여전히 유효하거나 확인 요청이 실패하면 기존 시간대별 오류 처리와 재시도를 적용합니다. `preprocessing/rental_history_month.py`로 중복을 제거하고 대여·반납 최초 수신 시각을 각각 확인합니다. 건별 원본과 지연 보고서는 기존 과거 대여이력과 분리합니다. `collection/rental_backfill.py`와 수집 워크플로우의 조회 목록·게시 확인 순서를 함께 유지합니다. 회차 간 반납 충돌은 대여만 보존하고 월별 보고서에 집계합니다. 수집기를 배포하거나 되돌릴 때 [변환기와 Pages 호환성](docs/collection.md#서울-대여이력-배포와-롤백-점검)을 확인합니다. 페이지 이동은 원본 수신 행 수, 월별 검증은 중복을 제거한 저장 건수를 기준으로 합니다. 같은 페이지의 단순 중복은 합치고, 앞 페이지에도 있던 거래는 새 페이지마다 한 번씩 `quality.cross_page_duplicates`로 집계합니다. 전체 건수가 같아도 페이지 간 중복은 누락 가능성이 있어 전날 보정본을 최대 두 번 보완합니다. 구버전의 전체 중복 건수만으로 페이지 간 중복을 추정하지 않습니다. 제외 사유는 고정 코드로만 집계하고 Pages에는 허용한 숫자 항목만 게시합니다. 수집 성공을 0건의 근거로 쓰지 않습니다. 반납 후에만 보이는 대여가 있을 수 있으므로 실시간 피처는 각 이벤트의 최초 수신 시각으로 제한하고 보정본의 정보를 과거로 소급하지 않습니다. 회차·월 경계와 중복 처리는 `tests/test_rental_history.py`, `tests/test_rental_history_month.py`에서 확인합니다.

## 학습셋 조합과 버전

월별 생성과 Prefect에서는 `feature_profile`로 조합명을 계산합니다. 서울 기상·기압 보완 정책의 버전은 `features/profile_versions.py`에서 관리합니다. 계산이 바뀌면 해당 버전을 올리고 기존 경로는 보존합니다. 조합명이 축약될 수 있으므로 이름을 직접 분해하지 말고 `profile_groups`와 월별 명세를 사용합니다.

## 정제와 학습셋 생성

1. [전처리 모듈](src/ai_backend/preprocessing/)의 입출력 형식과 [정제 명령](docs/preprocessing.md#데이터-정제-스크립트)을 확인합니다. 형식이 달라졌으면 샘플에서 컬럼명, 인코딩, 날짜, 대여소 키를 먼저 검증합니다. Drive에서 큰 ZIP을 직접 읽기 어렵다면 해당 파일을 로컬로 복사해 처리할 수 있습니다.
2. 파일의 기간, 키 중복, 행 수와 NULL을 확인하고 검증한 정제 결과를 `processed/`에 보관합니다. 기존 파일을 다시 계산할 때는 입력 범위와 교체 대상을 기록합니다. 전년 12월 대여분의 다음 해 1월 반납은 `rental_10min --january`로 반영합니다.
3. **데이터 목록·생성** 탭에서 월과 피처 조합을 선택합니다. 필수 입력은 대여소 기준판과 월별 10분 집계입니다. 입력 조회는 [`dataset_catalog.py`](src/ai_backend/features/dataset_catalog.py), 월별 입력 판정은 [`monthly_inputs.py`](src/ai_backend/features/monthly_inputs.py), 피처 생성은 [`build_monthly_dataset.py`](src/ai_backend/features/build_monthly_dataset.py), 정답 생성은 [`build_targets.py`](src/ai_backend/training/build_targets.py)를 확인합니다.
4. 기존 등록 패턴에 속하지 않는 새 원본·정제 파일은 **보유 데이터**에 미등록으로 표시됩니다. 지역별 CSV·Parquet 표는 [사용자 피처 만들기](docs/training/datasets.md#미등록-파일에서-사용자-피처-만들기)에서 파일, 결합 키, 실제 사용 가능 시각, 수치 열을 지정합니다. 정의는 공유 Drive의 `regions/<지역>/config/custom_features/`에 묶음별 JSON으로 저장합니다. 현재 서울 파이프라인은 서울 정의를 사용합니다. 공통 전처리가 필요한 기본 데이터는 [데이터 등록 파일](src/ai_backend/config/datasets.toml)과 해당 처리 모듈을 사용합니다.

- 월별 출력은 `data/training_sets/features-<조합>/YYYY-MM/`의 `features.parquet`, `targets.parquet`, `manifest.json`, `quality.json`입니다. 대시보드와 Prefect에서 생성·확인한 월 중 공유 가능한 결과만 `bike-ai/training_sets/features-<조합>/YYYY-MM/`에 게시합니다. 기존 로컬 결과는 데이터 상세에서 **Drive에 공유**를 누릅니다. 같은 월·조합에 다른 공유본이 있으면 기존 결과를 보존합니다. 팀원은 **학습** 탭에서 공유 Drive 학습셋을 선택할 수 있습니다.
- 서울·대전 월별 정답은 [PredictionHorizon](src/ai_backend/training/prediction_horizons.py)으로 구간을 정합니다. 생성 CLI에서 `--max-minutes 120`을 지정하면 0~30·30~60·60~120분의 대여·반납 6개 열을 만들며, 각 구간은 독립적으로 관측 여부를 확인합니다. 60분 외의 결과는 `horizon-30m/ 또는 horizon-120m-v2/` 아래에 보관합니다. 대전은 같은 분할의 실적만 사용합니다. 기존 60분 학습·평가 및 자동 공유 경로와 섞지 않습니다. [구간별 생성 테스트](tests/test_target_horizons.py)를 함께 확인합니다.
- 기존 60분 학습셋의 피처를 그대로 사용할 때는 [정답 확장 CLI](src/ai_backend/features/upgrade_targets.py)를 사용합니다. 원본의 정답 기준과 로컬 전용 판정을 유지하고, 이전 구간의 값이나 입력 판본이 달라지면 중단합니다. 새 판본의 `target_upgrade.parent_dataset_id`와 피처 SHA-256을 원본과 대조합니다. [정답 확장 테스트](tests/test_upgrade_targets.py)를 참고하세요.
- [기간 경계 처리](src/ai_backend/training/model_c_data.py)는 학습·검증·테스트별로 연속 선택한 월의 끝을 사용합니다. 각 정답의 종료 시각이 그 경계보다 늦을 때만 임시 결합 파일에서 해당 정답을 `NULL`로 바꿉니다. 경계가 바뀌면 [표본 수와 결측 테스트](tests/test_prediction_horizons.py), 이용량 평가 버전과 중단된 학습의 복구 키도 함께 점검합니다.
- 피처와 정답은 `station_no`와 `prediction_at_kst`로 결합합니다. 시간은 KST이고 10분 구간은 시작 시각을 포함하고 종료 시각을 제외합니다. 수집이 확인된 0건과 관측이 없는 구간의 `NULL`을 구분합니다.
- 학습 피처에는 예측 시각까지 이용 가능했던 값을 씁니다. 날씨 실황은 현재 1시간 시차를 두고, 교통은 선택 월 시작 직전 56일의 같은 요일·시간대 평균을 사용합니다. 행사 피처는 보관된 일정을 사용하므로, 당시 공개 시점을 확인할 수 없다는 제약을 검증 결과에 남깁니다.
- S-DoT는 대상 월 전에 공개된 센서 위치 기준판과 이전 관측으로 월별 프로필을 만듭니다. 주간 공개 시차 가정, 센서 반경, 사용한 원본을 정제 manifest에 남깁니다. 명령과 입력 규칙은 [S-DoT 정제 안내](docs/seoul/preprocessing-cli.md#s-dot-유동인구-피처)을 참고합니다.

서울 월별 피처·정답의 대량 쿼리는 [대여소 배치 처리](src/ai_backend/features/station_batches.py)를 사용합니다. 대여소 정렬과 범위 필터는 같은 문자열 키를 사용하고, 월 경계 정답을 계산할 때는 다음 달의 필요한 10분 실적까지 유지합니다. 이웃 피처는 예측할 대여소만 범위로 나누고 참조할 이웃을 같은 범위로 잘라내지 않습니다. 새 결합은 배치 크기를 바꿔도 모든 열과 결측 위치가 같은지 검사합니다. [메모리 측정 스크립트](scripts/benchmark_monthly_dataset.py)의 결과는 로컬에만 둡니다.

## 모델 C 학습과 알고리즘 추가

웹의 **학습** 탭에서 LightGBM·XGBoost·CatBoost·Random Forest 중 하나를 골라 **학습 시작**을 누릅니다. 기본 선택은 LightGBM입니다. 학습 CLI와 Prefect CLI에서는 `--algorithm`으로 같은 네 알고리즘을 선택할 수 있습니다.

1. 같은 피처 조합에서 학습 월과 그 이후의 검증 월을 선택합니다. [`model_c_data.py`](src/ai_backend/training/model_c_data.py)의 피처·정답 결합과 월 경계 검사를 사용합니다. 알고리즘을 비교할 때 피처 조합과 학습·검증 기간을 맞춥니다.
2. 기본 60분 기준으로 선택한 알고리즘으로 `0~30분 대여`, `0~30분 반납`, `30~60분 대여`, `30~60분 반납` 회귀 모델을 따로 학습합니다. 각 모델은 자기 정답이 관측된 행을 사용합니다.
3. 알고리즘별 범주형 변환, 학습, 예측과 저장은 [`training/`](src/ai_backend/training/)에서 연결합니다. 월별 Parquet, 학습·검증 월 선정, 결측 정답 처리와 [`model_c_metrics.py`](src/ai_backend/training/model_c_metrics.py)의 MAE 계산은 공통으로 재사용합니다.
4. 웹은 [학습 폼 상태](src/ai_backend/ui/training_settings_state.py)에서 학습 백엔드의 설정 스키마로 입력값을 검증합니다. 알고리즘 설정을 바꿀 때는 해당 스키마의 기본값·한국어 라벨·조건을 갱신하고, 실행 요약의 설정과 저장된 모델 manifest 및 MLflow params가 일치하는지 확인합니다. [성능 검증 탭](src/ai_backend/ui/model_validation.py)에서 실행별 알고리즘과 검증 기간을 함께 표시합니다.

| 알고리즘 | 학습 입력에서의 범주형 처리 | 모델 파일 |
| --- | --- | --- |
| LightGBM | 학습 데이터에서 만든 정수 코드와 범주형 열 지정 | `.txt` |
| CatBoost | 범주형 값을 문자열로 넘기고 결측 범주의 표현을 통일 | `.cbm` |
| XGBoost | 범주형 타입을 지정하고 `enable_categorical=True` 사용 | `.json` 또는 `.ubj` |
| Random Forest | 학습 월의 문자열을 정수 코드로 변환하고 처음 보는 값과 결측은 NaN으로 처리 | `.skops` |

- 모델 재사용을 위해 `manifest.json`에 피처 순서, 범주형 변환 규칙, 학습·검증 월과 모델 파일명을 보관합니다. 알고리즘을 추가할 때는 이름과 설정도 기록합니다. `metrics.json`에는 월별·전체 타깃별 MAE·MSE·RMSE, 표본 수와 전체 타깃의 평균을 저장합니다. 실측 재고 MAE는 시작·종료 정각 재고가 있는 60분·120분 예측에서 계산합니다.
- 최종 학습은 [공통 워커 관리](src/ai_backend/training/worker_process.py)를 거쳐 한 타깃씩 실행합니다. 새 학습기는 로컬에 준비한 Parquet 경로와 범주 사전만으로 입력을 복원하고 워커 종료 후 부모에서 파일을 확정합니다. Optuna 탐색 경로도 함께 확인합니다. [워커 테스트](tests/test_target_workers.py)에서 이전 워커 종료, 중단 처리, 동일 조건의 예측값을 비교합니다. 메모리 실험은 가상환경 실행기를 포함한 하위 프로세스까지 측정합니다.
- [대기열 학습 입력 재사용](src/ai_backend/training/queue_staging.py)은 한 번의 `run_queue` 안에서만 적용합니다. 같은 지역·학습셋 경로·피처 조합·예측 구간·학습 및 검증 월의 실험을 연달아 등록하면 월별 피처와 정답을 결합한 Parquet을 재사용할 수 있습니다. 같은 월별 학습셋에서 모델 설정이나 `--training-features`만 바꿔도 재사용합니다. 결합이 필요할 때 현재 실행을 포함해 최대 64건의 연속된 로컬 요청에서 필요한 열을 모읍니다. 조건이 달라지거나 명세가 손상되면 그 앞까지만 확인합니다. 전체 열을 쓰는 요청이 있으면 전체를 결합합니다. 학습과 진단에는 각 실험이 선택한 입력만 사용하고, 필요한 열이 캐시에 없으면 해당 월을 다시 결합합니다. 실험마다 검증 사본을 새로 만들고, 원본 체크섬·명세·열 순서·정답 기준·기간 경계와 결합 파일 체크섬을 확인합니다. 로컬 전용 입력은 캐시에서 제외합니다.
- LightGBM·Random Forest 학습 행렬을 채우거나 검증 예측을 계산할 때 한 배치의 float32 입력 배열이 약 16 MiB 이내가 되도록 최대 65,536행에서 열 수에 따라 줄입니다. 모델과 Arrow 버퍼, 전체 학습 행렬은 이 한도에 포함되지 않습니다.
- `MODUTA_SCRATCH_DIR` 또는 운영체제 임시 폴더에 한 분할의 결합 파일만 보관합니다. 분할 변경 시 이전 파일을 비우고, 정상 종료·안전 정지·예외 시 임시 폴더를 정리합니다. 강제 프로세스 종료로 남은 폴더는 다음 실행에서 재사용하지 않습니다. SQLite에 저장한 대기 순서나 모델별 중간 저장 파일은 별도로 유지합니다.
- 범주 코드 표는 학습 때 정한 순서대로 DuckDB에 일괄 등록합니다. 메모리맵 방식의 학습 입력은 Arrow 열을 대상 행렬에 직접 기록합니다. 변경 시 `tests/test_queue_staging.py`로 월 경계와 원본 변경·대전 가중치·결측값을, `tests/test_workflow_runner_prefect.py`로 결합 횟수와 독립 모델 게시를 확인합니다.
- [모델별 저장 모듈](src/ai_backend/training/model_artifacts.py)은 타깃 하나를 저장한 후 `.partial/<시도>/progress.json`의 `completed`를 갱신합니다. 파일만 남아 있는 타깃을 완료로 간주하지 않습니다. 중간 폴더는 로컬에만 보관하고 최종 실행만 목록·공유에 사용합니다. 저장 방식을 변경할 때는 `tests/test_model_artifacts.py`에서 중단·파일 손상·동일 ID 재시도를 확인합니다.
- 네 알고리즘의 로컬 학습 결과 기본 경로는 `data/models/model_c/run-*/`이고 `--models-dir`로 실행 폴더들의 상위 경로를 바꿀 수 있습니다. 팀 공용 모델과 평가 결과의 루트는 `PredictionHorizon.model_root(drive)`로 결정합니다. 60분은 기존 models 아래에, 30분과 120분은 각각 horizon-30m, horizon-120m-v2 하위에 저장합니다. 로컬에서 완성한 실행 폴더에 구간별 모델 전체, `manifest.json`, `metrics.json`이 있는지 확인한 뒤 함께 공유합니다.
- [모델 진단](src/ai_backend/training/model_diagnostics.py)은 경계를 검사한 학습·검증 고정 표본과 실제 모델을 사용합니다. 새 알고리즘에는 트리 수를 제한한 예측과 중요도 계산을 추가합니다. [화면](src/ai_backend/ui/model_diagnostics.py)에서 불러온 설정은 원본 검증·튜닝 월과 로컬 전용 제한을 유지해야 합니다. `tests/test_model_diagnostics.py`와 `tests/test_model_c_training.py`로 설정 편집, 전체 검증 점수와 표본 점수의 구분, 표본이 동일한 경우 마지막 MAE 일치를 확인합니다.
- **성능 검증** 탭은 설정 모델 폴더와 Drive의 알고리즘별 실행 폴더를 조회합니다. [저장 모델 검증 모듈](src/ai_backend/training/evaluate_model_c.py)에서 학습 때 저장한 범주 변환을 복원하고, 같은 피처 조합의 이후 월로 검증합니다. CatBoost·XGBoost·Random Forest 모델의 manifest에 필요한 값은 [알고리즘별 학습과 저장 형식](docs/training/models.md#xgboost로-학습하기)를 확인합니다.

- Random Forest(`random_forest`)는 타깃별로 관측한 행만 디스크 메모리맵에 씁니다. 피처는 float32, 정답은 float64입니다. `max_samples`는 트리마다 추출할 비율이며 입력 행렬 전체의 크기는 그대로입니다. 대규모 학습 전 [측정 절차](docs/training/models.md#메모리와-저장-모델-재검증)로 짧은 기간부터 확인하고 학습·검증 월, 트리 수, `n_jobs`, 피처 수와 프로세스 최대 메모리를 함께 기록합니다.
- 공유 모델은 팀에서 저장한 `.skops` 파일 전체와 manifest를 사용합니다. 학습한 scikit-learn 버전, 실행 ID, 타깃, 피처 순서, 범주 코드가 일치해야 합니다. 설정이나 저장 형식을 바꿀 때 [메모리와 재검증 테스트](tests/test_random_forest_memory.py)에서 임시 파일 정리와 저장 전후 지표를 확인합니다.

## 학습 관리 기능을 확장할 때

웹은 로컬과 Drive에서 모델과 지표를 읽습니다. 학습 및 재검증 이력은 [run_history.py](src/ai_backend/training/run_history.py)의 로컬 MLflow 추적과 Drive 게시를 사용합니다. 월별 통합 실행은 [Prefect 워크플로우](src/ai_backend/flows/training_pipeline.py)를 사용합니다. 설정과 실행 예시는 [워크플로우 안내](docs/training/workflows.md#prefect-워크플로우-실행)를 참고합니다.

### 데이터와 실행 기록

- 월별 학습셋의 manifest에 입력 파일 SHA-256, 생성 코드의 Git 커밋, 피처 조합을 기록합니다. 학습·검증 실행은 각각 사용한 학습셋 ID를 참조합니다. [품질 검사](src/ai_backend/features/monthly_quality.py)는 대여소·시각 키 중복을 차단하고 누락 기간, 피처 결측률, 정답별 유효 행 수와 비율을 기록합니다. 운영·수집 근거가 있는 0건은 유효한 정답에 포함합니다.
- 모델 C 한 번의 학습에서 나온 구간별 모델 전체를 하나의 모두타 `run_id`로 묶습니다. 실행자 ID와 표시 이름은 각 PC의 `.env`에 지정할 `MODUTA_OPERATOR_ID`, `MODUTA_OPERATOR_NAME`에서 받아 **요청 시점**에 전달합니다. 같은 사람은 여러 기기에서 같은 ID를 쓰고, 웹은 해당 ID로 Drive 기록을 필터링합니다.
- 각 PC의 로컬 MLflow에서 실행을 기록합니다. 알고리즘·설정은 params, 수치 지표는 metrics, 모두타 실행 ID와 실행자 ID는 `moduta.run_id`·`moduta.operator_id` 태그, 학습·검증 데이터 버전은 dataset inputs에 남깁니다. 구간별 모델 전체와 기존 manifest·지표 보고서는 artifacts로 보관합니다. 재검증은 원래 모델의 모두타 실행 ID를 참조하는 새 평가 기록으로 남깁니다.
- Drive에는 알고리즘별 실행 폴더를 사용하고 MLflow의 추적 DB는 각 PC에 둡니다. 공유된 `run.json`과 `artifacts/`는 [`mlflow-export-import`의 형식](https://github.com/mlflow/mlflow-export-import/blob/master/README_export_format.md)을 따릅니다. 기존 실행도 웹에서 열 수 있으며, 실행자 정보가 없는 모델은 ‘미기록’으로 표시합니다. 저장 형식을 바꿀 때는 샘플 실행을 별도 로컬 MLflow에 가져와 모두타 ID, 실행자, 데이터셋, 지표, 구간별 모델 전체를 대조합니다. 대상 MLflow가 새로 발급한 실행 ID와 모두타 ID를 구분합니다.

### 평가와 워크플로우

- **V3 실험별 입력 선택** — `ai_backend.flows.training_pipeline`에서 `--features month season weekend --training-features month weekend`로 실행하면 월·계절·주말이 저장된 월별 학습셋에서 기본 열과 월·주말만 학습합니다. 같은 학습셋을 쓰는 다른 실험은 `--features`를 유지하고 `--training-features`만 바꿉니다. 옵션을 생략하면 기존처럼 전체 모델 입력 열을 사용하고, 값 없이 지정하면 대여소·격자·요일·10분 시간대만 사용합니다.
- **저장·재개·재평가** — 선택한 묶음 ID는 모델의 `manifest.json`에서 `training_features`로, 실제 입력 순서는 `feature_columns`로 확인합니다. `training_features`가 없으면 기존 전체 입력 모델이고 빈 목록은 기본 열만 선택한 모델입니다. 두 설정은 실제 열이 같아도 중간 저장을 공유하지 않습니다. 명시적 선택을 쓴 모델은 재검증·독립 테스트·서울 Q04에서 월별 명세의 피처 묶음과 실제 열을 대조한 뒤 저장 순서로 예측합니다. 선택하지 않은 열은 학습셋에 남아 있어도 됩니다. 기존 전체 입력 모델은 전체 열이 일치해야 합니다. Q04의 정답은 고정 평가셋만 사용합니다. 변경 시 `test_training_feature_selection.py`, `test_model_artifacts.py`, `test_q04.py`를 함께 확인합니다.
- `WorkflowRequest.features`는 월별 생성·공유 경로를 결정합니다. `training_features`는 학습·검증 월 모두에 존재해야 하며, 실제 열과 순서는 모델의 `feature_columns`에 기록합니다. 일부 열을 빼도 원본의 공유 제한은 유지합니다. Optuna 탐색과 최종 학습은 같은 선택 묶음과 열 순서를 사용합니다. 추천 설정을 복사해도 선택 묶음과 튜닝 검증 월을 유지합니다. [선택 검증](tests/test_training_feature_selection.py)에서 동일한 입력 버전과 표본 수를 확인합니다.

- Optuna 탐색은 [`tune_model_c`](src/ai_backend/training/tune_model_c.py)에서 월별 입력과 데이터 버전을 Study당 한 번 준비합니다. 한 Trial은 공통 설정으로 전체 타깃을 학습하고 검증 월의 대여·반납 지표만 계산합니다. 테스트 월은 탐색에 전달하지 않습니다. 탐색 범위나 조건을 변경하면 [`tuning_space`](src/ai_backend/training/tuning_space.py)가 기존 알고리즘 스키마로 검증하는지, 실제 학습 횟수와 추천 점수가 일치하는지 확인합니다. 실행 방법은 [Optuna CLI](docs/training/workflows.md#optuna로-모델-c-공통-설정-탐색)를 참고합니다.
- Optuna의 실행 중인 Study는 각 PC의 로컬 SQLite에 저장합니다. 재개 시 데이터 버전·평가 지표·탐색 범위를 대조하고, 완료한 Trial과 중단한 시도를 구분합니다. Prefect 재시도와 MLflow 이력 변경을 검증할 때 같은 Study ID의 완료 Trial 수와 부모·자식 실행 수를 함께 확인합니다. 월별 통합 요청의 `--tune-trials`는 1위 Trial의 설정을 후속 모델 학습에 전달합니다.
- 학습 탭은 `run_tuning_flow`로 탐색을 시작하고 로컬 Study의 Trial 상태로 진행률과 추천 순위를 표시합니다. 추천 설정을 변경할 때는 선택한 Trial의 전체 적용값이 상세 화면, 복사본, 사용자 정의 폼, 최종 모델의 manifest에서 일치하는지 확인합니다.
- 튜닝은 [TuningContext](src/ai_backend/training/tuning_context.py)를 거쳐 학습·검증 월, 입력 폴더와 원본 Study를 확인합니다. 재개와 추천 설정 적용 시점에도 같은 지역을 사용합니다. 대전은 2026년 독립 테스트 월을 탐색에 포함하지 않습니다. 변경 후 `tests/test_regional_tuning.py`, `tests/test_regional_dashboard.py`, `tests/test_regional_workflow.py`에서 CLI·화면·자동 재학습을 검증합니다.
- 완료 Study는 서울의 경우 Drive 루트, 대전의 경우 `regions/daejeon/` 아래의 `tuning_studies/<study_uuid>/<share_digest>/`에서 읽습니다. 재학습 결과에 원본 Study·Trial과 데이터 버전을 연결하고 로컬 MLflow와 공유 모델에서도 같은 출처를 확인합니다. 자세한 팀원 작업 순서는 [두 PC에서 튜닝 결과 공유와 기본 설정 비교](docs/training/workflows.md#두-pc에서-튜닝-결과-공유와-기본-설정-비교)를 참고합니다.
- 기본 설정 대비 튜닝 개선율은 같은 알고리즘과 학습 데이터 조건에서 생성한 두 모델의 같은 독립 테스트 기록으로 계산합니다. 기본 실행 또는 원본 Trial 출처를 확인할 수 없는 경우, 평가 조건이 다른 경우와 기본 점수가 0인 경우를 구분합니다.
- 손실함수와 모델 선택 지표를 독립적으로 지정합니다. 모델 C의 전체 타깃별 유효 행에서 같은 후처리로 오차를 계산한 뒤 타깃별 점수의 산술평균을 최소화합니다. 선택 지표는 MAE(기본)·MSE·RMSE이며, 타깃 하나라도 표본이 없으면 종합 점수는 `null`입니다.
- 독립 테스트 월은 실제 학습·모델 선택에 쓰인 모든 월보다 뒤에 두고 새 평가로 기록합니다. 추천 Trial에서 가져온 설정은 최종 학습 조건을 바꿔도 원래 튜닝 검증 월(`tuning_validation_months`)을 최종 검증 월(`validation_months`)과 별도로 보관합니다. 독립 테스트 결과의 MLflow 지표·입력은 `test`로 구분합니다. 공정한 비교에는 월별 평가 데이터 체크섬, 정답·후처리 기준 및 타깃별 표본 수가 필요합니다.

- [60분 재고 기준 모델](src/ai_backend/training/inventory_benchmarks.py)은 현재 재고 유지와 평소 순반납량 반영입니다. 검증 월 시작 전 56일에서 같은 대여소·요일·정각의 1시간 대여·반납량을 평균냅니다. 10분 실적 여섯 칸을 모두 확보한 시간만 사용합니다. 세 방법은 양쪽 정각 실측과 과거 평균이 확보된 공통 표본에서 평가하고 재고 하한은 0대입니다.
- 기준별 60분 재고 MAE·RMSE·편향과 개선율은 `metrics.json`과 MLflow에 기록합니다. 개선율은 `100 × (기준 MAE − 모델 MAE) / 기준 MAE`이며 기준 MAE가 0이면 산출 불가입니다. 평가 대상 정각·대여소 수, 양쪽 실측 확보 수와 확보율, 비교에 사용한 공통 표본 수를 기록합니다. 시간대별 MAE와 표본 수는 전체 비교 결과와 함께 보관합니다.
- 모델과 설정 선택에 쓴 과거 검증 기간, 선택 후 성능을 확인하는 이후 과거 테스트 기간, 실시간 평가를 구분합니다. 실시간 평가에서는 예측값과 생성 시각을 먼저 저장한 뒤 실측을 결합합니다. 정각 재고로는 60분 뒤 정각 상태를 평가합니다. 30분 실측 오차와 구간 중 고갈·포화 평가는 해당 시점의 관측이 확보된 기간에 적용합니다.
- 부족·포화 기준을 확정하면 판정 기준 버전, 5단계 Macro-F1, 매우 부족·매우 포화 각각의 정밀도·재현율·표본 수를 함께 기록합니다. 마일리지 효과는 후보 선정·제안·참여·재고 변화와 비교 대상을 관측한 운영 평가에서 다룹니다.
- 워크플로우 상태 변경은 `WorkflowRecord`의 잠금 안에서 갱신하고, 정지 요청은 처리 경계에서 확인합니다. `stopping`은 실행 중인 상태입니다. 실제 종료 처리는 `execute_workflow`에서 수행합니다. 대여·반납 누적 통계 구조가 달라지면 `MonthlyCheckpoint.identity`의 `flow_statistics` 판본을 변경합니다. 순위용 `SELECTION_METRICS`와 표시용 `REPORT_METRICS`를 구분합니다. 평가 방식을 변경하면 버전과 입력 범위를 확인하고 `tests/test_workflow_stop.py`, `tests/test_model_c_metrics.py`에서 재개 결과를 검증합니다.

- 이어 실행의 이전 체크포인트는 로컬 모델과 지표의 검증·게시가 성공한 뒤에만 정리합니다. 모델은 실행 ID와 `fit_identity`, 검증 파일은 실행 ID와 대상 월을 확인합니다. 링크·Junction·다른 실행의 파일은 건드리지 않으며 정리 실패는 경고로 남깁니다. Drive 게시 재시도에는 완성된 로컬 모델을 사용합니다.
- 통합 워크플로우의 기록은 로컬 `data/workflows/`에 저장합니다. 정제·학습셋 생성·품질 확인은 월 단위로 실행하고 여러 학습 월을 한 모델 실행으로 묶습니다. 다시 실행할 때 입력과 출력 체크섬, 품질 기록, 모델에 기록된 데이터 ID를 확인합니다. 게시 실패는 동일 모델 ID로 재시도하며 완성된 공유 실행의 파일도 대조합니다.
- V3 실험은 `WorkflowRecord.experiment()`로 조회합니다. 지역별 로컬 `workflow.json`에서 `experiment`(명세 버전 1, 실험 ID, 그룹 ID, 제목, 설명)와 `request`(실행자, 학습·검증 월, 피처, 예측 시간, 알고리즘, 적용 설정과 탐색 조건)를 함께 저장합니다. 구버전 기록에 실험 정보가 없으면 기존 워크플로우 ID로 단독 실험을 식별하며 조회 때 파일을 수정하지 않습니다. 이 실험 ID는 MLflow 내부 실험 ID와 구분합니다.
- 워크플로우 CLI는 새 실행에 `--run-title`, `--run-description`, `--group-id`를 받습니다. 제목을 생략하면 생성일을 쓰며, 제목과 설명은 공유 모델과 MLflow에도 남으므로 비밀값을 입력하지 않습니다. 기본 그룹 ID는 해당 실험 ID입니다. 여러 실행을 묶으려면 동일한 그룹 ID를 지정합니다. `--resume`은 기존 명세를 유지합니다. 그룹 ID만으로 다음 실험을 자동 실행하지 않습니다.
- V3 로컬 대기열은 [WorkflowQueue](src/ai_backend/flows/workflow_queue.py)에서 관리합니다. 기본 DB는 `data/workflows/queue.sqlite3`입니다. 별도 경로를 쓰면 `create_workflow`에 넘긴 지역 분리 전 루트를 그대로 사용합니다. 한 루트에서 서울·대전은 한 번에 한 건만 처리하고 실험 명세와 진행 단계는 기존 지역별 `workflow.json`을 사용합니다. DB와 잠금 파일은 각 PC 로컬에 두고 Drive에 동기화하지 않습니다.
- `enqueue(job)`와 `enqueue_many(jobs)`는 등록 순서대로 저장합니다. 중복된 대기·실행 건이 있으면 묶음 전체를 취소합니다. `entries(region=..., group_id=..., status=...)`로 조회하고 대기 중인 건만 `cancel(entry_id)`로 취소합니다. 다시 등록할 때 이전 기록을 보존하고 맨 뒤에 새 항목을 추가합니다.
- 소비자는 `with queue.claim_next() as job:` 안에서만 해당 작업을 실행합니다. 대기 건이 없으면 `None`, 다른 소비자가 실행권을 보유하면 `FileExistsError`입니다. 미확인 정지 또는 첫 실패 중단이 있으면 `RecoveredOutcome`을 받습니다. 결과를 확인한 뒤 `queue.acknowledge((outcome.entry_id,))`로 해당 번호만 확인 처리하고 다음 실행권을 요청합니다. 실행 중에는 기존 안전 정지를 사용합니다. 재시작 뒤 `recover()` 또는 다음 실행권 요청 시 실제로 끝난 기록을 반영하고 종료 여부가 불분명하면 `interrupted`로 분리합니다. 중단된 실험을 자동 재학습하지 않습니다.
- [대기열 실행기](src/ai_backend/flows/workflow_runner.py)의 `run_queue`는 PC의 학습 실행권을 얻은 다음 등록 순서대로 한 건씩 `execute_workflow`에 전달합니다. 실험마다 독립된 Prefect 실행을 만들며 기존 검증과 모델 게시가 끝나야 다음 건을 시작합니다. 실행 중 추가한 실험도 처리하고 대기열이 비면 종료합니다. 종료 후 등록한 건은 실행기를 다시 시작해야 합니다. 로컬 웹의 **대기열 실행**, CLI와 Python에서 같은 실행기를 사용합니다. 단일 실험을 바로 실행하면 대기열을 거치지 않습니다.
- Python에서 `result = run_queue(queue)`로 받은 실패·정지 결과는 기본적으로 확인 전까지 남습니다. 결과를 출력하거나 저장한 후 `queue.acknowledge(result.pending)`을 호출합니다. 확인하지 않은 정지와 첫 실패 중단은 다음 실행에서 다시 보고되며 후속 실험은 대기합니다.

#### V3 대기열 CLI

아래는 서울의 같은 학습·검증 기간에 반복 횟수가 다른 두 실험을 등록해 순서대로 실행하는 예시입니다. `$drive`는 공유 Drive의 `bike-ai` 경로입니다. 별도 저장 위치를 쓸 때는 등록·실행·정지 명령에 모두 같은 `--workflow-dir`을 지정합니다.

```powershell
foreach ($rounds in 50, 100) {
    uv run --locked python -m ai_backend.flows.training_pipeline --enqueue --drive-root "$drive" --train-months 2025-05 2025-06 --validation-start 2025-07 --validation-end 2025-08 --max-minutes 120 --rounds $rounds --group-id rounds-test --run-title "서울 반복 $rounds"
    if ($LASTEXITCODE -ne 0) { throw "대기 등록 실패" }
}
uv run --locked python -m ai_backend.flows.workflow_runner
```

- 단일 워크플로우는 `--enqueue`를 생략하면 즉시 실행합니다. 피처 자동 조합은 `--enqueue`를 생략하면 미리보기만 합니다. 대기열 실행기는 같은 루트의 서울·대전 전체 대기 건을 처리합니다. 그룹 ID는 비교용이며 실행 범위를 제한하지 않습니다.
- **워크플로우 → 학습 피처와 실험 구성**에서 월별 학습셋에 담을 공통 피처 중 실제 학습에 사용할 범위를 고릅니다. 단일 실험은 바로 실행하거나 미리 본 뒤 등록합니다. 비교 실험은 **비교할 피처**만 바꾸며 나머지 선택 피처는 고정합니다. Optuna를 켜면 조합마다 별도 Study에서 설정을 찾고 해당 조합의 추천 설정으로 최종 학습합니다. 등록 전에 탐색과 최종 학습을 합친 최대 학습 횟수를 확인합니다.
- **실험 미리보기 → 대기열에 등록 → 대기열 실행** 순으로 진행합니다. 이 PC의 서울·대전 작업을 함께 등록 순서대로 처리하며 실행 중 추가한 대기 건도 포함합니다. 대기·실행 중인 전체 작업과 최근 종료 8건을 표시합니다. 대기 건은 취소할 수 있고 실행 중인 건은 해당 지역의 실행 기록에서 중지를 예약합니다. 화면 변경 시 `tests/test_workflow_experiments_ui.py`와 `tests/test_workflow_queue.py`를 함께 확인합니다.
- **워크플로우 → 실험별 성능 비교**에서 현재 지역의 같은 대기열 그룹에 등록한 서로 다른 실행이 두 개 이상이면 결과를 조회합니다. 재시도는 최신 상태만 표시합니다. 첫 등록 실험을 기본 기준으로 두며 기준과 MAE·MSE·RMSE는 바꿀 수 있습니다. 학습 시 검증한 구간별 대여·반납 지표의 산술평균으로 순위를 매기고, 개선율은 `(기준 오차 − 실험 오차) / 기준 오차 × 100`으로 계산합니다. 같은 점수는 같은 순위입니다. 기준 점수가 없거나 0이면 개선율을 표시하지 않습니다.
- 비교표는 [로컬 실행 기록과 모델](src/ai_backend/flows/workflow_comparison.py)의 학습·검증 데이터 버전, 예측 범위, 정답 기준과 검증 표본 수를 대조합니다. 30분 수요 MAE와 서울의 60·120분 재고 MAE는 참고값입니다. 학습 단계 시간은 마지막 학습 단계의 경과 초이며 모델을 재사용했다면 비웁니다. 독립 테스트와 Drive의 다른 PC 기록은 포함하지 않습니다. 변경 후 `tests/test_workflow_comparison.py`와 `tests/test_workflow_runner_prefect.py`를 확인합니다.
- [피처 조합 실험](src/ai_backend/flows/feature_experiments.py)은 서울·대전 공통입니다. `--features`는 월별 학습셋 구성이고 `--training-features`는 비교에 사용할 피처 범위입니다. 후자를 생략하면 월별 묶음 전체가 범위입니다. 그중 `--vary-features`에 지정한 묶음만 바꾸고 나머지는 고정합니다. 지정하지 않으면 범위 전체를 바꿉니다.
- `--feature-mode drop-one`은 모두 포함한 기준에서 하나씩 제외합니다. `add-one`은 고정 입력만 쓰는 기준에 후보를 하나씩 추가합니다. `all`은 고정 입력만 쓰는 경우부터 모든 부분집합을 만듭니다. 기준을 포함해 최대 64개 실험이며 전체 조합은 후보 6개까지입니다. 같은 그룹 ID로 등록하고 실행별 제목과 모델 ID는 분리합니다. 조합 생성 시 `--tune-trials 5`를 추가하면 조합당 최대 5개 후보를 탐색합니다. `--resume`은 기존 실험별로 사용합니다. 재개 시 피처 묶음·입력 열·실험 그룹이 바뀌면 중단합니다.
- **성능 검증 → 실험 그룹**에서 Drive로 공유한 같은 그룹의 모델을 찾고 모델 상세에서 실험 ID와 선택 피처를 확인합니다. 그룹이 없는 이전 모델은 전체 실험 그룹에서 확인합니다. MLflow에는 `moduta.group_id`, `moduta.experiment_id`, `moduta.training_features` 태그를 남깁니다. 다른 PC에서 모델 이력을 가져올 때 모델·지표·태그의 실험 정보를 대조합니다. Drive의 Study 요약은 조회용이며 탐색 재개에는 원래 로컬 저장소가 필요합니다.
- 예를 들어 월을 고정하고 계절·주말을 비교하면 월, 월+계절, 월+주말, 월+계절+주말의 4개 실험이 됩니다. 120분 설정이면 6개 모델씩 총 24개입니다. 아래 명령으로 미리 본 뒤 등록할 때만 끝에 `--enqueue`를 붙여 한 번 실행합니다. 순차 실행은 기존 `ai_backend.flows.workflow_runner`를 사용합니다. 변경 시 `tests/test_feature_experiments.py`로 확인합니다.

```powershell
uv run --locked python -m ai_backend.flows.training_pipeline --drive-root "$drive" --train-months 2025-05 2025-06 --validation-start 2025-07 --validation-end 2025-08 --max-minutes 120 --features month season weekend --feature-mode all --vary-features season weekend --run-title "달력 비교"
```

- 대기 중이거나 실행 중인 실험은 웹의 **이어 실행**과 CLI의 `--resume`으로 순서를 건너뛸 수 없습니다. 등록 순서대로 실행하려면 **대기열 실행** 또는 `uv run --locked python -m ai_backend.flows.workflow_runner`를 사용합니다. 별도로 실행하려면 먼저 해당 대기 건을 취소합니다.
- 기본 동작은 오류를 기록한 뒤 다음 실험으로 진행합니다. 첫 실패에서 멈추려면 실행기에 `--stop-on-error`를 붙입니다. 잠금이나 대기열 상태 저장 오류가 발생하면 다음 실험을 시작하지 않습니다.
- 대기열 실험의 정지는 웹과 CLI 모두 실행 중인 등록 번호와 차수를 확인하고 `queue.sqlite3`의 `stop_requests`에 먼저 저장한 뒤 `workflow.json`에 반영합니다. JSON 반영이 끊겨도 다음 실행 경계와 게시·완료 전에 요청을 확인합니다. 상태 파일을 다시 읽지 못하면 종료 미확인으로 보고합니다. 정지 요청이 없는 일반 실패는 기존 오류 처리 설정을 따릅니다.
- 실행기가 정지 요청을 수락한 뒤 대기열 기록을 갱신하기 전에 종료되면 다음 대기열 실행은 정지 결과를 먼저 보고하고 멈춥니다. 정지 확인 후 앞선 미확인 실패가 있다면 별도로 보고합니다. 정지 완료 전에 실행기가 사라지면 `interrupted`로 남고, 정지 저장 오류가 기록되면 `failed`로 남습니다. 두 경우 모두 정지 결과를 확인할 때까지 후속 실험을 시작하지 않습니다. 복구된 실패는 실행기의 첫 실패 중단 설정을 따르며, 결과를 보고하다 다시 종료되면 다음 실행에 재전달합니다.
- 안전 정지는 별도 터미널에서 `uv run --locked python -m ai_backend.flows.workflow_runner --stop-current`로 요청합니다. 정지가 수락되면 현재 작업 경계에서 멈추고 나머지는 대기합니다. 게시 중에는 정지를 요청할 수 없습니다. 중단된 건을 대기열 끝에 다시 넣으려면 `uv run --locked python -m ai_backend.flows.training_pipeline --region seoul --resume <워크플로우ID> --enqueue`를 사용합니다. 대전은 `--region daejeon`을 지정합니다.
- CLI에서 안전 정지 또는 첫 실패로 멈춘 경우 출력된 `--acknowledge <대기열 번호>`를 다음 실행 명령에 추가합니다. 예를 들어 `uv run --locked python -m ai_backend.flows.workflow_runner --stop-on-error --acknowledge 12`는 12번의 결과를 확인하고 후속 작업을 시작합니다. 번호가 다르면 실행하지 않습니다. 웹은 결과 표시 후 자동으로 확인합니다.
- 실행기 종료 코드는 정상 0, 실패 포함 1, 안전 정지 3입니다. 변경 시 `tests/test_workflow_queue.py`, `tests/test_experiment_spec.py`, `tests/test_workflow_runner.py`, `tests/test_workflow_runner_prefect.py`를 확인합니다.

### 대기열 DB 복구

같은 PC의 대시보드와 CLI를 함께 업데이트합니다. 기존 실행기가 작업 중이면 완료 후 전환하세요. 처음 대기열을 열면 대기열 DB의 스키마를 버전 1에서 2로 전환하면서 같은 트랜잭션에서 `queue` 테이블 이름을 `queue_entries`로 바꿉니다. 등록 순서와 정지·실패 기록은 유지됩니다. 전환 후 구버전은 이 루트에서 단독 실행도 할 수 없습니다. 구버전이 필요하면 별도 루트를 사용하고 DB 버전만 수동으로 되돌리지 마세요.

시계열 검증과 피처 비교는 폴더를 공개하기 전에 지역별 회차 순서와 명세 해시를 `pending_groups`에 기록합니다. 등록 도중 강제 종료되면 같은 PC에서 대기열을 새로고침하거나 실행할 때 전체 그룹을 원래 순서로 복구합니다. 직접 실행은 등록 완료까지 차단합니다. 등록이 거절되면 미리 준비한 `.registering`의 이름을 `.rollback`으로 바꿉니다. 이름 변경이 실패하면 `group_withdrawals`에 지역과 임시 폴더를 기록합니다. 두 기록 중 하나라도 있으면 복구 시 철회를 마칩니다. **등록 철회를 확정하지 못했다는 메시지**가 나오면 자동 복구로 등록될 수 있습니다. 재등록이나 실행 전에 대기열과 명세를 대조하고 원하지 않는 대기 건을 취소하세요. 복구 중 누락·중복·변경이 보고되면 해당 지역의 `.group-*`와 `workflow-*` 폴더, DB를 보존하고 원본 명세를 확인하세요.

Python에서 `WorkflowQueue(root)`는 기본적으로 DB만 준비합니다. 조회와 취소는 다른 지역의 복구 상태와 관계없이 가능하며, 등록할 때는 대상 지역을 복구합니다. 모든 지역의 미완료 등록을 즉시 검사하고 복구하려면 `WorkflowQueue(root, recover_groups=True)`를 사용합니다. `queue.recover()`는 미완료 등록과 중단된 실행을 함께 확인합니다. 두 방식 모두 복구 오류를 호출자에게 전달합니다.

화면 새로고침은 실행 중인 작업이 없어도 중단된 그룹 등록을 확인합니다. 다른 프로세스가 등록 중이면 해당 지역은 다음 갱신 때 다시 확인합니다. 실행기는 등록이 끝난 대기열의 첫 작업에 해당하는 지역 잠금만 기다립니다. 이 잠금이 시간 초과되면 작업은 대기로 남고 뒤 순번도 앞지르지 않습니다. 특정 지역의 **실험 그룹 복구 보류**가 표시돼도 이미 등록된 정상 작업의 조회·취소와 중단 결과 확인은 가능합니다. CLI의 `--acknowledge`는 해당 번호를 확인한 뒤 다음 작업을 실행할 수 있습니다. 다른 그룹의 복구가 실패해도 CLI의 `--stop-current`는 현재 실행 건의 등록 번호와 차수를 확인해 안전 정지를 요청할 수 있습니다.

같은 워크플로우 루트에서 서울과 대전이 `queue.sqlite3` 하나를 사용합니다. DB가 처음부터 없는 단독 실행은 그대로 동작합니다. 기존 DB를 읽지 못하면 대기열 등록 여부를 확인할 수 없어 단독 실행과 이어 실행도 차수를 올리기 전에 중단합니다. **DB 삭제, 이름 변경, 빈 DB로 교체는 기존 대기 순서와 정지 요청을 잃게 하므로 피하세요.**

1. 화면이나 CLI의 SQLite 오류 코드를 기록합니다. 다른 프로세스의 쓰기 작업이 끝난 뒤 대기열을 새로고침합니다. 실행 계정의 폴더 접근 권한과 여유 공간을 확인합니다.
2. 문제가 계속되면 새 작업 등록을 멈춥니다. 실행 중인 학습이 안전하게 끝났는지 확인하고 같은 루트를 쓰는 대시보드와 CLI를 종료합니다. 원본을 보존한 채 지역별 실행 폴더와 DB, 존재하는 `-wal`, `-shm`, `-journal` 파일을 포함해 루트 전체를 별도 로컬 위치에 백업합니다.
3. 대시보드나 CLI로 열기 전에 복사본을 읽기 전용으로 열어 `PRAGMA integrity_check;`가 `ok`인지 확인합니다. `PRAGMA user_version;`으로 판본을 확인하고 아래에서 해당하는 쿼리 하나만 실행합니다. 판본이 다르거나 해당 테이블이 없으면 실행을 보류합니다.

   | 판본 | 등록 내역 조회 |
   | --- | --- |
   | v1 | `SELECT id, region, workflow_id, queued_attempt, status FROM queue ORDER BY id;` |
   | v2 | `SELECT id, region, workflow_id, queued_attempt, status FROM queue_entries ORDER BY id;` |

4. 해당 지역의 `workflow.json`에서 `id`와 DB의 `workflow_id`를 대조합니다. `queued_attempt`는 등록 당시의 차수입니다. 해당 등록 건이 실제로 시작됐으면 JSON의 `queue_entry_id`가 DB의 `id`와 같고 `attempt`는 `queued_attempt + 1`입니다. 시작 전 취소나 재등록이 있으면 이전 행과 최신 차수를 혼동하지 마세요.
5. `stop_requests`, `recovered_stops`, `recovered_failures`, `fail_fast` 기록도 확인합니다. `pending_groups`와 `group_withdrawals`가 있으면 임시 폴더와 대조합니다. 손상이 확인되면 동일 시점의 정상 백업을 별도 위치에서 검증합니다. 백업 이후의 등록·취소·정지를 확인할 수 없으면 자동 실행을 보류하고 담당자와 대조합니다.
6. 일치하는 상태로 복구한 뒤 **대기열 새로고침**으로 순서와 각 지역 실행 기록을 확인합니다. 대기열 실행은 실제 학습을 시작할 수 있습니다. 미확인 정지·실패 결과는 위 절차에 따라 확인한 뒤 진행합니다.

## V3 통합 검증

[서울·대전 통합 테스트](tests/test_training_platform_v3.py)는 임시 Drive에 두 지역의 작은 자료를 만들고 같은 그룹 ID로 4건을 등록합니다. Prefect와 LightGBM으로 실제 학습·검증·게시를 수행합니다. 모델 24개가 각 지역에 저장되는지, 기준 실험과 계절 추가 실험이 같은 월별 판본을 쓰는지, 지역별 순위와 MLflow 태그가 맞는지 확인합니다. 학습 횟수를 줄인 합성 데이터이므로 성능 목표 판정이나 실자료 처리 시간 추정에 사용하지 않습니다.

```powershell
uv run --locked pytest -q tests/test_training_platform_v3.py tests/test_workflow_comparison.py tests/test_resource_estimate.py
uv run --locked pytest -q tests/test_monthly_selection.py tests/test_feature_experiments.py tests/test_workflow_experiments_ui.py tests/test_regional_workflow.py
uv run --locked pytest -q tests/test_workflow_queue.py tests/test_workflow_runner.py tests/test_workflow_stop.py tests/test_queue_staging.py tests/test_workflow_runner_prefect.py
```

- 월 선택과 학습 조합이 달라지면 [기간 확인](src/ai_backend/flows/monthly_selection.py) → [실험 명세](src/ai_backend/flows/feature_experiments.py) → [입력 열 결정](src/ai_backend/training/feature_selection.py) 순으로 확인합니다.
- 비교표의 특정 행에 점수가 없으면 [지역별 실행 결과 조회](src/ai_backend/flows/workflow_comparison.py)를 확인합니다. 개별 점수는 있지만 순위가 없으면 [비교 조건과 기준값](src/ai_backend/ui/workflow_comparison.py)을 확인합니다.

## 검증과 인계

- 코드 변경 시 관련 테스트를 실행합니다. 저장소 CI는 `uv run --no-sync ruff check .`, `uv build`, `uv run --no-sync pytest`를 사용합니다. [CI 설정](.github/workflows/ci.yml)에서 화면(ui)과 워크플로우(workflow) 테스트 파일을 분리하고 나머지는 기본 탐색(core)으로 실행합니다. 세 그룹이 모두 통과해야 `CI / quality`가 성공합니다. 지연은 각 그룹의 테스트 이름, 180초 경과 시 출력되는 호출 스택과 종료 시 소요 시간 목록에서 확인합니다. 생성이나 학습 흐름을 검증할 때는 작은 기간이나 임시 데이터를 먼저 사용해 파일·행 수·지표를 확인합니다.
- 작업을 넘길 때 처리한 기간, 원본과 산출물 위치, 실행한 명령, 검증 결과, 누락 자료나 오류를 기록합니다. 일부 구간만 처리했다면 실제 완료 기간을 적습니다.
- GitHub 이슈와 PR은 [모두타 협업 규칙](https://github.com/MoDuTa/.github/blob/main/CONTRIBUTING.md)에 맞춥니다. 작업 PR 대상은 `develop`이고, 제목은 Conventional Commits 형식을 사용합니다.

## 지역별 공유 카탈로그 및 DEM

공유 Drive의 `regions/<지역>/config/catalog.json`에서 팀 자료의 한글 이름·경로 패턴과 피처 묶음을 확인하고 기존 ID를 유지합니다. 편집 후 대시보드의 목록 새로고침으로 확인하세요. 국내 DEM 항목에는 이름·설명만 기록하고 원본·고도 파생값·샘플·입력 경로를 공유 설정이나 사용자 피처로 등록하지 않습니다. [초기 등록과 공유 범위](docs/storage.md#지역별-보유-데이터와-피처-목록-공유)를 참고하세요.
