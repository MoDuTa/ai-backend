# 학습 관리 플랫폼 설계서

[문서 목차](../README.md) · [근거 기록 규칙](../README.md#근거-기록-규칙)

NiceGUI에서 실험을 선택하고 공통 Python 모듈이 데이터를 준비합니다. 로컬 실행기와 PC Worker가 학습 자원을 사용합니다. 공유 데이터와 모델은 Drive에, 실행 중인 대기열과 체크포인트는 실행 PC에 둡니다.

- [모듈과 입력 경로](#모듈과-입력-경로) · [Drive 폴더와 저장 규칙](#drive-폴더와-저장-규칙) · [데이터 등록과 피처 연결](#데이터-등록과-피처-연결)
- [대시보드 입력과 선택](#대시보드-입력과-선택) · [실험 등록과 대기열](#실험-등록과-대기열) · [코드별 회귀 검증](#코드별-회귀-검증)
- [화면 검수와 상태 전환](#화면-검수와-상태-전환) · [실행 비용 측정과 최적화](#실행-비용-측정과-최적화) · [공통 학습셋 통합 검사](#공통-학습셋-통합-검사)
- [구조 개편의 남은 확인 사항](#구조-개편의-남은-확인-사항) · [공유와 입력 자료 제한](#공유와-입력-자료-제한) · [지역별 피처 확인](#지역별-피처-확인)
- [추가 화면 검수](#추가-화면-검수)

## 모듈과 입력 경로

### 폴더 구조

[저장소 경로와 전환 기준](#drive-폴더와-저장-규칙)에서 기존 서울 경로와 지역별 경로의 대응 관계를 확인할 수 있습니다. `--drive-root`와 `MODUTA_DRIVE_ROOT`에는 두 구조 모두 **bike-ai 루트**를 지정하세요. 별도 폴더 이동 없이 기존 환경을 그대로 사용할 수 있습니다.

| 모듈 | 담당 기능 |
| --- | --- |
| [collection](../../src/ai_backend/collection) · [preprocessing](../../src/ai_backend/preprocessing) | 원본 수집, 누락 확인과 지역별 정제 |
| [config](../../src/ai_backend/config) · [features](../../src/ai_backend/features) | 데이터 카탈로그, 피처 조합과 월별 학습셋 |
| [training](../../src/ai_backend/training) · [flows](../../src/ai_backend/flows) | 정답 생성, 모델 학습·튜닝·평가, 실행 순서와 재시도 |
| [rebalancing](../../src/ai_backend/rebalancing) | 서울·대전 입력 변환, 재배치 엔진, 마일리지 정책 학습과 차량 배차 |
| [simulation](../../src/ai_backend/simulation) | 이용 이력 재생과 정책 비교 |
| [api](../../src/ai_backend/api) | 지자체 요청 검증과 서울 지정일 추론 |
| [ui](../../src/ai_backend/ui) | 로컬 관리 화면과 원격 요청 화면 |
| [core](../../src/ai_backend/core) · [storage](../../src/ai_backend/storage) · [drive](../../src/ai_backend/drive) | 지역별 경로 설정, 파일 공유, 원격 학습 요청과 PC Worker |

지역 차이는 [서울 입력](../../src/ai_backend/rebalancing/adapters/seoul.py)과 [대전 입력](../../src/ai_backend/rebalancing/adapters/daejeon.py)에서 확인하세요. 모듈별 [테스트](../../tests)와 [자동 검사](../../.github/workflows)는 저장소 루트에서 찾을 수 있습니다.

### 정제부터 추론까지

1. `preprocessing/`에서 대여·반납 실적, 정각 실측 재고, 교통 승하차 및 문화행사 자료를 정리합니다.
2. `features/`에서 0건과 결측을 구분하고 예측 기준 시각 이전 기록으로 평균 대여·반납량을 계산합니다. 월별 학습셋 생성에서는 달력·공휴일, 날씨, 주변 교통·행사·유동인구 정보를 선택해 대여소와 기준 시각에 연결합니다.
3. `training/`에서 LightGBM·XGBoost·CatBoost·Random Forest 중 하나로 예측 구간마다 대여와 반납 모델을 각각 학습합니다. 최대 60분이면 4개, 120분이면 6개입니다. 현재 재고에 누적 예상 반납량을 더하고 누적 예상 대여량을 뺍니다. 정각 기준 60분·120분 예측은 시작·종료 실측 재고가 있을 때 평가합니다.
4. `api/`는 [지자체 통합 API 계약](../inference/architecture.md#지자체-통합-api-계약)을 검증하고 지정일의 저장 모델과 피처로 [서울 전체 계획](../inference/architecture.md#서울-full_plan-로컬-검증)과 [트럭 목표 갱신](../inference/architecture.md#truck_targets-요청)을 처리합니다. 실시간 피처 생성과 10분 주기 호출은 별도입니다.

모델 C의 구간과 대여·반납 정답 열 순서는 [prediction_horizons.py](../../src/ai_backend/training/prediction_horizons.py)에서 정의합니다. 월별 생성과 학습, 평가, 공유에서 같은 예측 구성을 사용합니다. 새 웹 화면은 **120분 · 모델 6개**로 시작합니다. 0~30분, 30~60분, 60~120분 구간별로 대여량과 반납량을 각각 예측합니다. 60분을 선택하면 앞 두 구간만 사용합니다.

## Drive 폴더와 저장 규칙

아래에서 공유 경로는 각 PC의 `bike-ai` 기준이다. 실제 데이터 이동은 별도 작업이다.

| 용도 | 기존 서울 | 지역 통일 후 서울 | 주요 소비자 |
| --- | --- | --- | --- |
| 대여·반납, 재고, 기준판 | `raw/bike/seoul`, `processed/bike/seoul` | `regions/seoul/{raw,processed}/bike` | 카탈로그, 월별 생성, 정제, 시뮬레이션, 재고 평가 |
| 교통, 행사, 유동인구 | `{raw,processed}/<종류>/seoul` | `regions/seoul/{raw,processed}/<종류>` | 카탈로그, 월별 입력, S-DoT 정제 |
| 기상, 지형 | `{raw,processed}/<종류>` | `regions/seoul/{raw,processed}/<종류>` | 기상·고도 입력, 출처 확인 |
| 공휴일 | `raw/calendar/holiday` | `common/calendar/holiday` | 서울·대전 공통 입력 |
| 지역 설정 | `regions/seoul/config` | 동일 | 공유 카탈로그, 사용자 피처 |
| 월별 공유본 | `training_sets` | `regions/seoul/training_sets` | 대시보드, 게시, 원격 요청, PC Worker |
| 모델과 재검증 | `models` | `regions/seoul/models` | 모델 조회·게시, 실행 이력, Worker |
| 고정 평가셋 | `evaluation/seoul` | `regions/seoul/evaluation` | Q04 공유 |
| 튜닝 결과 | `tuning_studies` | `regions/seoul/tuning_studies` | Optuna 공유 |
| 작업 큐 | `jobs/<worker>` | 동일 | Drive API, PC Worker |

대전은 기존 `regions/daejeon/`을 유지한다. 전국 자료 중 이미 지역으로 옮긴 파일과
`config/`만으로 서울 전체의 이전 여부를 판단할 수 없다. 전국 자료의 재분류와
유동인구·행사 보관 전환은 별도 이관 단계에서 처리한다.

로컬 `data/` 아래에는 `training_sets`, `models/model_c`, `optuna`, `workflows`,
`evaluation`, `simulation_cache`를 둔다. 대전 로컬 월별 결과는 예측 시간 폴더 아래
`regions/daejeon`에 둔다. 60분은 별도 하위 폴더가 없고 30분은 `horizon-30m`,
120분은 `horizon-120m-v2`다. 이전 8개 모델 경로는 사용하지 않는다.

### 선택 순서와 운영 범위

1. 대시보드·학습 CLI·PC Worker의 공유 루트는 명시한 `--drive-root`를 우선하고 없으면
   `MODUTA_DRIVE_ROOT`에서 읽는다. 지역 폴더를 루트로 입력하지 않는다. 명령별 필수 인자는 유지한다.
2. 서울 원본과 정제본은 종류별로 기존 위치가 남아 있으면 먼저 사용한다. 예를 들어
   `processed/bike/seoul/`을 옮겨도 `processed/weather/`는 계속 읽는다. 공휴일은
   `raw/calendar`가 없어지고 `common/calendar`가 있을 때 지역 공통 경로를 쓴다.
3. 서울 학습셋·모델·평가·튜닝 폴더는 각각 기존 위치가 우선이다. 기존 폴더가 없고
   해당 지역 폴더 또는 `regions/seoul/processed`가 있으면 지역 경로를 쓴다.
   `regions/seoul/config`만 생성한 기존 팀 환경은 전환되지 않는다. 새 환경을 처음 구성할 때는
   `regions/seoul/processed`를 먼저 준비한다. 원격 요청은 Drive API에서 실제로 확인되는
   학습셋·모델 폴더만 사용한다. PC Worker는 게시 직후 실제 모델 루트(`models` 또는
   `regions/seoul/models`)를 로컬 복구 기록에 저장한다. 재시작해도 같은 위치에서
   파일별 체크섬을 확인하고, 위치 기록이 없는 이전 작업만 기존 탐색 규칙을 적용한다.
4. 같은 종류의 자료를 두 위치에 나눠 두지 않는다. 이전 중에는 해당 자료의 생성·게시를 멈추고
   동기화가 끝난 뒤 기존 폴더까지 정리해야 한다. 기존 위치에 빈 폴더를 남겨도 우선 선택될 수 있다.
   동기화 결과가 다른 PC에서 동시에 쓰는 문제는 경로 선택만으로 해결되지 않는다.
5. 월별 정제본에 기록된 서울 자전거 입력의 경로는 비교할 때만 같은 키로 처리한다.
   해시가 다르면 재사용하지 않는다. 생성 당시 명세와 기존 파일은 변경하지 않는다.
   새 서울 학습셋은 구버전과 같은 비교 키를 쓰고 실제로 읽은 위치가 다르면 별도로 기록한다.
   S-DoT 정제본도 Drive 안의 기준판 지정 경로와 입력 체크섬을 기존 키로 기록한다.
   이전된 입력의 실제 위치는 `source_locations`에서 확인할 수 있다.

### v1 공유 형식과 롤백

- 카탈로그 생성기는 공휴일 파일 패턴과 메타데이터 패턴을 모두 구버전에서 읽을 수 있는
  `raw/calendar/holiday/`로 저장한다. 현재 클라이언트는 조회할 때 실제 위치인
  `common/calendar/holiday/`도 찾는다. 기존 카탈로그에 직접 저장한 공통 경로도 읽을 수 있다.
- 서울 Q04 v1은 실제 파일에서 체크섬을 구한 후 `processed/bike/seoul/` 형식으로 입력 키를 기록한다.
  이 키로 평가셋 ID를 계산하므로 단순 이동으로 기존 점수와의 연결이 달라지지 않는다.
- 서울 월별 학습셋과 정답 확장본은 `source_files`와 `source_versions`에 이전 전 경로를 기록한다.
  경로가 달라진 항목은 `source_locations`에 비교 키와 실제 상대 경로를 함께 남긴다.
  대전 전용 경로와 기존 명세는 변경하지 않는다. 새 서울 NASA SRTM 카탈로그도 구버전이
  지원하는 경로를 쓴다. 명세나 표의 `local_only` 표시는 항상 우선한다.
- 구버전으로 복귀할 때는 생성과 게시를 멈추고 실제 파일과 공유 폴더도 기존 위치로 복구한다.
  전환 도중 이미 지역 경로가 기록된 Q04 평가셋은 ID가 달라지므로 명세를 직접 수정하지 않는다.
  해당 평가셋과 점수는 보존하고 지역 경로를 지원하는 버전으로 조회한다.
  공휴일·SRTM의 새 경로가 직접 기록된 기존 카탈로그는 롤백 전에 호환본으로 복원한다.
  지역 경로만 기록된 이전 학습셋은 보존하고, 필요하면 구버전 호환본을 별도 폴더에 다시 생성한다.

### 보유 데이터 목록 조회

로컬 대시보드의 **목록 새로고침**은 PC에 동기화된 폴더를 읽는다. Google Drive 동기화를 강제로 실행하지 않는다.

1. 지역별 기본 TOML에 `regions/<지역>/config/catalog.json`을 적용하고 사용자 피처 정의를 한 번 읽는다. 그룹의 입력과 출력이 로컬 계산 모듈의 정의와 일치할 때만 해당 이름을 학습 선택에 사용한다.
2. `FileIndex`가 선택 지역의 원본·정제 파일을 한 번 탐색한다. 같은 목록에 등록 패턴과 수집 기록 패턴을 적용하고 남은 자료는 폴더별로 묶는다. 지역 폴더의 `archive/`, 설정·모델·평가 폴더, 로컬 전용 고도 자료는 탐색에서 제외한다. 기존 카탈로그에서 `regions/<지역>/archive/`를 직접 지정한 자료는 등록 항목으로만 표시하고 기존 사용자 피처의 명시적 참조도 유지한다. NASA SRTM은 허용된 파일만 표시한다.
   전국 대여소의 `raw/bike/nationwide/station/` 아래에서는 `YYYY-MM-DD` 폴더만 자동 탐색한다. 공유 카탈로그에 `raw/bike/nationwide/station/{month}/seoul/stations.csv` 등을 등록하면 월별 폴더에서도 선택 지역의 패턴에 맞는 파일을 읽는다. 같은 폴더의 다른 자료는 미등록 목록에 추가하지 않는다.
3. 화면을 다시 열면 프로세스 메모리에 최대 8개 Drive·지역 조합을 보관하며 각 조합에서 마지막으로 조회한 예측 시간과 카탈로그 버전을 확인한다. 60초 이내라도 수동 갱신, 지역 변경, 예측 시간 변경, 생성·게시 후 조회에서는 다시 탐색한다. 폴더 탐색이나 대전 120분 정답의 보정·증강 명세 확인에 실패하면 해당 목록을 재사용하지 않는다.
4. CSV·XML·Parquet의 수록 기간은 최대 2,048개까지 경로, 기간 산정 규칙, 파일 식별 정보, 크기, 수정·변경 시각과 5분 단위 시간 구간을 기준으로 재사용한다. 파일 정보가 유지된 채 내용만 바뀌면 다음 구간에 다시 갱신한다. 기간 계산 중 읽기 오류가 발생하면 그 결과는 파일별 기간 캐시나 전체 목록 캐시에 남기지 않는다. 5분 구간이 바뀌면 60초가 지나지 않은 목록도 갱신한다.
5. 학습셋은 조회할 때마다 예측 시간에 해당하는 폴더와 게시 상태를 확인한다. 월별 생성·학습·정답 확장·게시에는 원래의 파일 및 버전 검사를 적용한다. 서버를 재시작하면 두 캐시가 모두 비워진다.

#### 조회 시간 검증

이전 성능 측정에서는 같은 Windows PC의 동기화 Drive에서 `cd4719b`와 개선 코드를 번갈아 두 차례씩 별도 프로세스로 실행했다. 120분 기준 `list_datasets` 호출부터 반환까지 초 단위로 측정했다. 각 개선 프로세스에서는 최초 탐색, 같은 설정으로 재접속, 수동 갱신 순으로 조회했다.

| 지역 | 기존 | 개선 후 첫 조회 | 1분 내 다시 열기 | 수동 갱신 |
| --- | ---: | ---: | ---: | ---: |
| 서울 | 21.431~26.060 | 4.289~4.467 | 0.375~0.507 | 2.030~2.474 |
| 대전 | 11.843~12.954 | 2.823~3.043 | 0.016~0.020 | 0.490~0.875 |

서울 203개 항목·파일 5,137개, 대전 42개 항목·파일 1,844개로 각 지역의 반환 목록 지문이 모든 실행에서 일치했다. 목록에는 비어 있는 등록 항목도 포함한다. 브라우저 렌더링과 월별 학습 입력 검사는 제외했다. 이 수치는 #61 병합 전 측정값이다. 현재 통합본은 임시 폴더에서 탐색 횟수와 결과를 확인하며 Drive 자체 캐시와 네트워크 상태에 따라 소요 시간은 달라진다.

#### 연결 경로와 조회 실패

대전 120분 정답을 증강할 때는 `regions/daejeon/processed/bike/rental_10min/manifest.json`에서 10분 실적의 수록 범위를 확인한다. 명세 또는 Drive 루트 아래의 상위 폴더가 같은 Drive 안의 다른 경로로 연결돼 있어도 다음 제한이 적용된다.

- 목록은 해당 증강 후보를 제외한다. 내부 ID 판본과 60분 기준 정답이 있어 자동 선택 중 증강 가능 여부를 확인하는 경우와 기존 증강 실행을 재개하는 경우에는 연결 경로 오류로 중단한다.
- 정책 A에서 내부 ID 판본이 없는 기존 자료는 이 검사를 생략한다. 유효한 120분 사전 생성본이 있으면 10분 실적 명세 없이도 자동 선택할 수 있다. 사전 생성본으로 고정한 실행도 이 검사를 생략한다.
- 목록 새로고침만으로는 복구되지 않는다. 연결된 상위 폴더는 실제 폴더로 바꾸고 10분 실적과 같은 판본의 명세를 해당 경로에 일반 파일로 복원한다. 동기화가 끝나면 목록을 새로고침하고 기존 실행을 재개한다. 입력 판본이 달라졌다면 기존 학습셋을 보존하고 새로 생성한다.

별도의 보정 명세 `station_rekey_v1/manifest.json`은 파일 자체가 같은 Drive 안의 공유 가능한 대전 명세를 가리켜도 된다. 목록과 월별 생성은 검증한 실제 대상에서 명세를 읽고, 보정 표는 원래 `station_rekey_v1/` 아래에서 찾는다. 월별 생성 시 내부 ID 판본과 보정 파일 체크섬을 검증한다. 보정 폴더 자체의 연결, Drive 외부 대상, 게시 중인 명세는 허용하지 않는다.

다른 자료에도 적용되는 목록 조회 기준은 다음과 같다.

- Drive 루트 자체는 마운트 경로를 사용할 수 있다. 하위 심볼릭 링크와 Windows 정션은 대상이 같은 Drive·지역에 있더라도 새 목록과 사용자 피처 파일 선택에서 제외한다. 실제 파일 경로를 등록한다.
- 이미 저장된 사용자 피처는 기존 호환 규칙을 유지한다. 원래 경로와 실제 대상이 모두 선택한 지역에서 허용되고 공유 제한 검사도 통과하면 내부 링크를 참조할 수 있다. 이 경우에도 새 목록에 링크 항목이 생기지는 않는다.
- 폴더를 읽기 전후에 실제 경로와 폴더 식별 정보를 대조한다. 변경이나 열거 오류가 감지되면 그 폴더에서 읽은 파일과 하위 폴더 목록을 함께 폐기한다. 미등록 파일도 그룹화 직전에 실제 경로와 일반 파일 여부를 확인한다. 이 검사에서 빠진 항목이 있으면 목록을 캐시하지 않고 다음 조회에서 다시 확인한다.
- 선택 자료의 기본 폴더가 없으면 빈 결과를 허용한다. 접근 권한이나 동기화 오류가 있으면 다른 자료를 표시하고 다음 조회에서 다시 탐색한다.

현재 범위는 로컬 대시보드의 조회와 표시다. 대전 원격 학습 활성화, 보관 대상 이동, 기존 실행 기록 일괄 변환, 두 경로에 중복 저장된 파일의 내용 대조와 실제 파일 이전은 별도 작업이다.

## 데이터 등록과 피처 연결

### 새 데이터를 Drive에 보관하고 한글 목록·학습 피처로 연결하기

팀원이 “이 데이터를 추가해 줘”라고 요청하면 기존 [데이터 등록 파일](../../src/ai_backend/config/datasets.toml)과 Drive에서 같은 자료의 제공 기관·데이터셋 ID·경로를 먼저 찾습니다. 기존 자료에 기간만 추가하는 경우 같은 경로와 등록 ID를 이어 씁니다. 새 자료라면 아래 순서대로 처리합니다. **보유 데이터 한 항목은 같은 의미의 파일을 모은 표이고, 피처 한 묶음은 학습 시 함께 선택할 출력 열입니다.** 예를 들어 기존 ‘대여소 주변 시간 승하차’ 표 하나에서 ‘주변 버스 승하차’와 ‘주변 지하철 승하차’를 각각 선택할 수 있습니다.

#### 1. 원본과 정제본의 경로 정하기

- 공유 루트는 각 PC의 `$drive` 또는 `MODUTA_DRIVE_ROOT`가 가리키는 `bike-ai`입니다. 서울 자료는 위 표의 `raw/`·`processed/` 관례를 우선하고, 다른 지역은 `regions/<지역 ID>/raw/`·`regions/<지역 ID>/processed/`를 사용합니다. 지역 ID는 [지역 경로 정의](../../src/ai_backend/features/regions.py)에서 확인합니다. 같은 자료를 서울 루트와 지역 폴더 양쪽에 복제하지 않습니다.
- `raw/`에는 제공 기관에서 받은 파일을 원래 이름·형식으로 보관합니다. `processed/`에는 키 정규화, 시간 변환, 공간 매핑, 집계 등 재현 가능한 처리를 마친 표를 보관합니다. 수집 기록에는 기관·원본 링크·요청 기간·실제 수록 기간·파일명을, 정제 기록에는 입력 파일·출력 키·단위·시간 기준·누락 구간을 남깁니다.
- **한 행의 의미, 키, 단위가 같은 파일을 같은 상대 경로 아래에 둡니다.** 월마다 받은 같은 표는 연도·월별로 분할해도 됩니다. 센서 관측, 센서 위치 기준판, 센서와 대여소의 매핑처럼 행의 의미가 다르면 폴더와 목록 항목도 나눕니다. [미등록 파일 탐색](../../src/ai_backend/features/dataset_catalog.py)은 마지막 폴더가 `YYYY`, `YYYY/MM`, `YYYY-MM`이면 날짜 부분을 떼고 같은 상위 경로의 파일을 묶습니다. 다른 디렉터리 구조를 쓰는 기존 자료는 그대로 두고 아래 경로 패턴으로 묶습니다.

#### 2. 보유 데이터에서 경로 대신 한글 이름으로 표시하기

서울 팀 공용 자료는 [datasets.toml](../../src/ai_backend/config/datasets.toml)에 **원본과 정제본을 각각** `[sources.<고유 ID>]`로 등록합니다. `name`은 보유 데이터에 표시할 한글 이름, `kind`는 `원본` 또는 `정제`, `pattern`은 Drive 루트 기준 상대 경로, `description`은 한 행의 의미와 시간 기준입니다. 확인한 `source_url`, `keys`, `unit`을 추가하고, 정제 모듈이 있으면 `preprocess`에 모듈명을 적습니다. `coverage`는 [카탈로그 코드](../../src/ai_backend/features/dataset_catalog.py)가 지원하고 실제 파일 구조와 맞는 방식만 씁니다.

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

서울 기본 등록은 `datasets.toml`을 사용합니다. 대전은 [등록 모듈](../../src/ai_backend/features/registry.py)에서 `config/daejeon.toml`과 공통 공휴일을 함께 읽습니다. 대전 자료 추가 시 기존 패턴과 한 행의 의미가 같은지 확인하고, 수집·검증 기록은 데이터 표와 분리합니다. 등록한 경로 밖의 새 표는 미등록으로 표시됩니다.

대전 월별 생성은 [대전 처리 모듈](../../src/ai_backend/features/daejeon_monthly.py)에서 전월 기준판·기록 기반 정답과 독립적으로 선택하는 16개 피처 묶음을 지원합니다. 달력·기상·평소 이용량은 [대전 보조 입력](../../src/ai_backend/features/daejeon_context.py), 최근 실적과 고도·SD·OD·DC는 대전 처리 모듈을 확인합니다. 대전 피처를 추가할 때 긴 경로용 단축 코드도 dataset_catalog.py에 등록하고 tests/test_daejeon_context.py에서 조합 복원을 검증합니다. 고도는 이웃의 직전 이용량 파일 없이도 사용할 수 있어야 합니다. 공유 카탈로그의 그룹을 추가할 때 실제 계산과 화면 선택도 연결하고 `tests/test_daejeon_catalog.py`와 `tests/test_daejeon_monthly_dc.py`로 검증합니다. 대전 출력은 예측 시간별 학습셋 루트 아래 `regions/daejeon/`에 분리합니다. 학습·성능 검증·워크플로우 탭은 서울과 대전을 지원합니다. 대전 워크플로우는 정제된 타슈 자료에서 시작하며, 요청과 실행 기록에 지역을 유지합니다. 변경 시 tests/test_regional_dashboard.py와 tests/test_regional_workflow.py로 전환·재개·공유 경로를 확인합니다. 대전의 월 선택은 features/daejeon_periods.py를 따르며 지역별 경로와 MLflow 실패 이력은 분리합니다. 지역을 확장할 때는 목록 조회, 월별 생성, 학습, 시뮬레이션 지원 여부를 각각 명시합니다.

대전의 평소 이용량 그룹은 [B 방식 정제](../../src/ai_backend/preprocessing/daejeon_profile_b.py)를 사용합니다. 정답 선택과 독립적으로 V4를 적용합니다. `profile_quality`는 10분 및 0~30·30~60·60~90·60~120분 구간에 대해 표본 수와 추정 칸 비율을 제공합니다. 신규 B v2 조합의 경로는 `features-dj3-`로 시작합니다. 기존 A 조합과 섞지 않고 월별 manifest의 `rental_profile.basis`와 내부 ID·V4 입력 판본을 검증합니다.

대전 정답 정책은 [정책 정의](../../src/ai_backend/training/daejeon_policy.py)와 [화면 설명](../../src/ai_backend/ui/daejeon_policy.py)을 함께 관리합니다. A는 기록 기반, B는 V4 추정 0건 포함, C는 B와 같은 표본에서 추정 구간만 가중치 0.5로 학습합니다. 정답 정책은 모델 C의 예측 시간별 2·4·6개 회귀 타깃과 구별합니다. 추정 칸 수와 가중치는 피처에서 제외하고 검증·테스트에는 가중치를 적용하지 않습니다. 규칙이나 가중치를 바꿀 때는 기존 산출물을 보존하고 정책 버전·저장 경로·실행 이력과 테스트를 함께 갱신합니다. 월별 생성과 Prefect에서 같은 정책을 사용하고 `tests/test_daejeon_target_policies.py`로 모델과 MLflow의 기록을 대조합니다.

#### 3. 의미 단위로 학습 피처 등록하기

한 묶음에는 **같은 대상·사용 가능 시각·유효 기간을 가지고 함께 선택할 수치 열**을 넣습니다. 예를 들어 대여소별 시간 대기질의 `pm10`·`pm25`는 ‘대여소 주변 미세먼지 농도’ 한 묶음입니다. 측정소 좌표는 매핑 입력으로 관리합니다. 예측 시각 이후에 공개되는 일일 확정치는 시간 관측과 분리합니다. 제공 기관의 공개 시차나 적절한 유지 시간을 확인할 수 없으면 그 제약을 기록하고, 가용성이 확인된 입력부터 연결합니다.

| 자료의 형태 | 팀원 AI가 할 작업 |
| --- | --- |
| 이미 대여소별·격자별·전체 공통 수치 표이고 최신 유효값을 붙이면 되는 경우 | **사용자 피처**로 등록합니다. 미등록 항목은 화면의 **사용자 피처 만들기**를 사용할 수 있습니다. 한글 소스로 이미 등록된 항목에는 이 버튼이 표시되지 않으므로 아래 Python 등록 함수를 사용합니다. |
| 반경 내 시설 합계, 과거 같은 요일 평균, 여러 표의 시간·공간 결합 등이 필요한 경우 | [전처리 모듈](../../src/ai_backend/preprocessing)에서 학습 가능한 표를 먼저 생성합니다. 팀 공용 기본 피처로 제공할 때는 TOML의 `[features.<ID>]`에 한글 `label`, 출력 `columns`, 입력 소스 ID 목록 `sources`를 선언하고 [월별 입력 판정](../../src/ai_backend/features/monthly_inputs.py)과 [실제 피처 생성](../../src/ai_backend/features/build_monthly_dataset.py)에 연결합니다. 화면에 새 기본 열의 한국어 설명이 필요하면 [열 의미 목록](../../src/ai_backend/ui/data_workspace.py)도 갱신합니다. 한 소스를 두 묶음으로 나누는 예시는 `features.bus`·`features.subway`, 정제부터 월별 입력까지 연결하는 예시는 `features.population_sdot`를 참고합니다. |

사용자 피처는 [CustomFeature와 register_custom_feature](../../src/ai_backend/features/custom_features.py)를 사용하면 웹에서 입력한 것과 같은 검사를 거쳐 Drive에 공유됩니다. 다음 예시는 위 정제본의 두 달을 한 묶음으로 등록합니다. 실행 환경의 `MODUTA_DRIVE_ROOT`와 실제 검증한 월을 사용합니다. 120분은 예시 데이터의 유지 시간 가정입니다.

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

#### 4. 인계 전에 확인할 결과

1. **보유 데이터**에서 해당 지역의 원본·정제가 각 한글 항목으로 묶이는지(서울 등록 소스 기준), 파일 수·실제 예시 행·기간이 맞는지 확인합니다. 다른 해의 같은 자료와 이름이 비슷한 다른 표도 함께 대조합니다.
2. 실제 자료가 있는 서울 월 하나에서 **사용 가능 입력**의 한글 묶음을 선택해 작은 범위로 검증합니다. 생성된 `features.parquet`에서 출력 열·단위·대표 값을 원본과 대조하고, `station_no × prediction_at_kst` 중복, 공개 직전·직후 값, 만료 후 `NULL`을 확인합니다. `manifest.json`에서 피처 조합·입력 버전, `quality.json`에서 결측률을 확인합니다.
3. 코드 변경 시 [월별 피처 선택 테스트](../../tests/test_monthly_feature_selection.py)의 카탈로그 검색·월별 선택·사용자 피처 결합 사례를 참고해 관련 검사를 실행합니다. 인계 기록에는 **지역 / 원본·정제 상대 경로 / 보유 데이터 한글 이름 / 피처 이름과 ID / 실제 수록·검증 월 / 공개 시차·누락**을 남깁니다. 팀원은 같은 코드 버전과 공유 Drive를 사용해 새로고침한 뒤 같은 피처를 선택할 수 있습니다.

## 대시보드 입력과 선택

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
- 대시보드의 강화학습은 실행마다 `spawn`으로 별도 Python 프로세스를 띄웁니다. 웹 서버는 학습 슬롯과 최근 진행 상태를 보관하고, 자식은 입력 로딩부터 OR-Tools 배차와 PPO 갱신·저장까지 담당합니다. 진행 내역과 종료 결과만 파이프로 받고 중단 요청은 공유 이벤트로 보냅니다. 학습용 데이터와 모델은 프로세스 간에 복사하지 않습니다. 종료 결과 없이 자식이 종료되면 실패로 표시합니다.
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
- 보유 데이터 목록과 새 사용자 피처에는 실제 파일 경로를 사용하세요. Drive 내부를 가리키는 심볼릭 링크와 Windows 정션도 목록에서 제외합니다. 기존 피처의 참조 조건은 [연결 경로와 조회 실패](#연결-경로와-조회-실패)를 참고하세요.
- 공유 카탈로그와 사용자 피처 정의, 학습셋 게시 상태는 매번 확인합니다. 수록 기간은 파일 크기와 수정 시각 등 파일 정보가 같을 때 최대 5분간 재사용합니다. 학습 입력과 체크섬 검증에는 목록 캐시를 쓰지 않습니다.
- 화면의 조회 시간은 폴더 연결부터 목록과 피처 경로를 확인할 때까지입니다. [목록 조회 방식과 검증 기준](#보유-데이터-목록-조회)을 참고하세요.

상단 **지역**에서는 **서울**과 **대전**만 선택할 수 있습니다. 서울은 기본 선택이며 기존 경로의 서울 자료와 공통 입력을 사용합니다. Drive 연결이 끊겨도 서울과 대전을 전환해 이 PC에 저장한 학습셋과 검증 기록을 조회하고 시뮬레이션을 재생할 수 있습니다. 대전의 원본·정제 자료와 공유 학습셋은 연결된 Drive에 `regions/daejeon/` 폴더가 있을 때 표시됩니다. 전국 API의 `page_*.json.gz`도 실제 행을 미리 볼 수 있습니다. 월별 학습셋 생성과 성능 검증은 두 지역에서 지원합니다. 두 지역 모두 학습 탭에서 모델을 학습할 수 있습니다. 대전은 [모델 C 학습 CLI](guide.md#대전-모델-c-학습-cli)도 지원합니다.

**지역 → 대전 → 보유 데이터**에서 [등록된 자료](../../src/ai_backend/config/daejeon.toml)의 이름을 누르면 수록 기간, 파일 목록과 예시 행을 볼 수 있습니다. 10분 실적, 평소·최근 이용량, 모델 C 정답은 각각 월별 파일을 한 항목에 묶습니다. 대전과 공통으로 쓰는 공휴일과 전국 API의 대전 대여소 자료는 본래 경로에서 읽습니다. 대시보드를 재시작하면 등록 변경이 반영되며, 이후 같은 유형의 파일을 추가하면 목록 새로고침으로 확인할 수 있습니다.

서울에서 월을 고르면 그 월에 사용할 수 있는 입력과 입력별 파일명·생성되는 피처 컬럼·한국어 의미를 표시합니다. 대여소 기준판과 월별 10분 대여·반납 집계는 필수이며, 공휴일 원본과 정제된 날씨·강수형태·버스·지하철·행사·S-DoT는 해당 월 자료가 준비되면 선택할 수 있습니다. 기본 데이터의 설명과 경로는 [데이터 등록 파일](../../src/ai_backend/config/datasets.toml)에 관리합니다.

### 서울·대전 공통 월별 처리

화면과 Prefect는 [MonthlyPipeline](../../src/ai_backend/flows/monthly_pipeline.py)을 사용합니다. 지역, Drive 루트, 로컬 학습셋 루트, 피처 조합을 한 번 지정합니다. [MonthInputs](../../src/ai_backend/features/monthly_inputs.py)가 지역별 필수 입력과 선택 가능한 피처를 판정합니다.

| 단계 | 공통 처리 | 지역별 차이 |
| --- | --- | --- |
| `prepare` | 월별 필수 입력과 선택 피처 확인 | [서울 전처리](../../src/ai_backend/flows/seoul_preparation.py)는 10분 집계·최근 이용량·S-DoT를 준비할 수 있습니다. 대전은 정제된 타슈 전월 기준판과 기록 기반 정답이 필요합니다. |
| `generate` | 월별 피처·정답 생성. 재시도 시 입력 체크섬 대조 | 서울은 로컬 학습셋 루트, 대전은 그 아래 `regions/daejeon/`에 저장합니다. 화면은 기존 월을 덮어쓰지 않습니다. |
| `verify` | 지역·월·피처 조합, 파일 체크섬, 행 수와 품질 보고서 확인 | 지역 표시가 없는 기존 학습셋은 서울로 취급합니다. |
| `publish` | 검증한 학습셋 ID로 공유. 다른 버전은 덮어쓰지 않습니다. | 서울은 `training_sets/`, 대전은 `regions/daejeon/training_sets/`에 게시합니다. |

대전의 **데이터 목록·생성** 탭에서 만든 월별 학습셋은 로컬에 저장합니다. **워크플로우**에서 실행하면 품질 검사 후 공유 가능한 학습셋과 모델을 지역별 Drive 경로에 게시합니다.

### 미등록 파일에서 사용자 피처 만들기

1. 상단에서 지역을 고른 뒤 **보유 데이터**에서 미등록 자료를 선택하고 **사용자 피처 만들기**를 엽니다. UTF-8 CSV·CSV.GZ 또는 Parquet에서 같은 형식의 파일을 고릅니다.
2. 대여소 번호, 기상 격자 또는 전체 대여소 공통 중 연결 기준을 고릅니다. 실제 공개·이용 가능 시각 열, 수치 열과 값의 최대 유지 시간을 지정하고 저장합니다.
3. 월을 고르면 **사용 가능 입력**에서 피처 묶음을 선택할 수 있습니다. **워크플로우 → 추가 피처**에서도 선택할 수 있습니다.

공유 Drive의 `regions/<지역>/config/custom_features/`에 묶음별 JSON을 저장합니다. **등록한 사용자 피처**에서 해당 지역의 묶음을 조회할 수 있습니다. 정의에는 Drive 기준 상대 경로를 기록합니다. 서울 학습셋에는 예측 시각까지 공개된 최신 값이 유지 시간 안에 있으면 붙이고, 값이 없으면 `NULL`입니다. 같은 키·시각의 행이 중복되면 학습셋 생성 중 오류를 표시합니다. 월별 manifest에는 사용한 피처 정의, 출력 열, 정의와 원본의 체크섬을 함께 기록합니다. 다른 PC에서는 같은 Drive를 연결하고 목록을 새로고침하면 됩니다.

전국 API의 `page_*.json.gz`는 지역에 맞는 열과 결합 키를 갖춘 표로 정제한 뒤 등록합니다. CLI에서는 생성·워크플로우 명령의 `--features`에 JSON 파일명 확장자를 뺀 `custom_...` ID를 지정할 수 있습니다.

## 실험 등록과 대기열

### 학습 관리 기능을 확장할 때

웹은 로컬과 Drive에서 모델과 지표를 읽습니다. 학습 및 재검증 이력은 [run_history.py](../../src/ai_backend/training/run_history.py)의 로컬 MLflow 추적과 Drive 게시를 사용합니다. 월별 통합 실행은 [Prefect 워크플로우](../../src/ai_backend/flows/training_pipeline.py)를 사용합니다. 설정과 실행 예시는 [워크플로우 안내](guide.md#prefect-워크플로우-실행)를 참고합니다.

#### 데이터와 실행 기록

- 월별 학습셋의 manifest에 입력 파일 SHA-256, 생성 코드의 Git 커밋, 피처 조합을 기록합니다. 학습·검증 실행은 각각 사용한 학습셋 ID를 참조합니다. [품질 검사](../../src/ai_backend/features/monthly_quality.py)는 대여소·시각 키 중복을 차단하고 누락 기간, 피처 결측률, 정답별 유효 행 수와 비율을 기록합니다. 운영·수집 근거가 있는 0건은 유효한 정답에 포함합니다.
- 모델 C 한 번의 학습에서 나온 구간별 모델 전체를 하나의 모두타 `run_id`로 묶습니다. 실행자 ID와 표시 이름은 각 PC의 `.env`에 지정할 `MODUTA_OPERATOR_ID`, `MODUTA_OPERATOR_NAME`에서 받아 **요청 시점**에 전달합니다. 같은 사람은 여러 기기에서 같은 ID를 쓰고, 웹은 해당 ID로 Drive 기록을 필터링합니다.
- 각 PC의 로컬 MLflow에서 실행을 기록합니다. 알고리즘·설정은 params, 수치 지표는 metrics, 모두타 실행 ID와 실행자 ID는 `moduta.run_id`·`moduta.operator_id` 태그, 학습·검증 데이터 버전은 dataset inputs에 남깁니다. 구간별 모델 전체와 기존 manifest·지표 보고서는 artifacts로 보관합니다. 재검증은 원래 모델의 모두타 실행 ID를 참조하는 새 평가 기록으로 남깁니다.
- Drive에는 알고리즘별 실행 폴더를 사용하고 MLflow의 추적 DB는 각 PC에 둡니다. 공유된 `run.json`과 `artifacts/`는 [`mlflow-export-import`의 형식](https://github.com/mlflow/mlflow-export-import/blob/master/README_export_format.md)을 따릅니다. 기존 실행도 웹에서 열 수 있으며, 실행자 정보가 없는 모델은 ‘미기록’으로 표시합니다. 저장 형식을 바꿀 때는 샘플 실행을 별도 로컬 MLflow에 가져와 모두타 ID, 실행자, 데이터셋, 지표, 구간별 모델 전체를 대조합니다. 대상 MLflow가 새로 발급한 실행 ID와 모두타 ID를 구분합니다.

#### 평가와 워크플로우

- **V3 실험별 입력 선택** — `ai_backend.flows.training_pipeline`에서 `--features month season weekend --training-features month weekend`로 실행하면 월·계절·주말이 저장된 월별 학습셋에서 기본 열과 월·주말만 학습합니다. 같은 학습셋을 쓰는 다른 실험은 `--features`를 유지하고 `--training-features`만 바꿉니다. 옵션을 생략하면 기존처럼 전체 모델 입력 열을 사용하고, 값 없이 지정하면 대여소·격자·요일·10분 시간대만 사용합니다.
- **저장·재개·재평가** — 선택한 묶음 ID는 모델의 `manifest.json`에서 `training_features`로, 실제 입력 순서는 `feature_columns`로 확인합니다. `training_features`가 없으면 기존 전체 입력 모델이고 빈 목록은 기본 열만 선택한 모델입니다. 두 설정은 실제 열이 같아도 중간 저장을 공유하지 않습니다. 명시적 선택을 쓴 모델은 재검증·독립 테스트·서울 Q04에서 월별 명세의 피처 묶음과 실제 열을 대조한 뒤 저장 순서로 예측합니다. 선택하지 않은 열은 학습셋에 남아 있어도 됩니다. 기존 전체 입력 모델은 전체 열이 일치해야 합니다. Q04의 정답은 고정 평가셋만 사용합니다. 변경 시 `test_training_feature_selection.py`, `test_model_artifacts.py`, `test_q04.py`를 함께 확인합니다.
- `WorkflowRequest.features`는 월별 생성·공유 경로를 결정합니다. `training_features`는 학습·검증 월 모두에 존재해야 하며, 실제 열과 순서는 모델의 `feature_columns`에 기록합니다. 일부 열을 빼도 원본의 공유 제한은 유지합니다. Optuna 탐색과 최종 학습은 같은 선택 묶음과 열 순서를 사용합니다. 추천 설정을 복사해도 선택 묶음과 튜닝 검증 월을 유지합니다. [선택 검증](../../tests/test_training_feature_selection.py)에서 동일한 입력 버전과 표본 수를 확인합니다.

- Optuna 탐색은 [`tune_model_c`](../../src/ai_backend/training/tune_model_c.py)에서 월별 입력과 데이터 버전을 Study당 한 번 준비합니다. 한 Trial은 공통 설정으로 전체 타깃을 학습하고 검증 월의 대여·반납 지표만 계산합니다. 테스트 월은 탐색에 전달하지 않습니다. 탐색 범위나 조건을 변경하면 [`tuning_space`](../../src/ai_backend/training/tuning_space.py)가 기존 알고리즘 스키마로 검증하는지, 실제 학습 횟수와 추천 점수가 일치하는지 확인합니다. 실행 방법은 [Optuna CLI](guide.md#optuna로-모델-c-공통-설정-탐색)를 참고합니다.
- Optuna의 실행 중인 Study는 각 PC의 로컬 SQLite에 저장합니다. 재개 시 데이터 버전·평가 지표·탐색 범위를 대조하고, 완료한 Trial과 중단한 시도를 구분합니다. Prefect 재시도와 MLflow 이력 변경을 검증할 때 같은 Study ID의 완료 Trial 수와 부모·자식 실행 수를 함께 확인합니다. 월별 통합 요청의 `--tune-trials`는 1위 Trial의 설정을 후속 모델 학습에 전달합니다.
- 학습 탭은 `run_tuning_flow`로 탐색을 시작하고 로컬 Study의 Trial 상태로 진행률과 추천 순위를 표시합니다. 추천 설정을 변경할 때는 선택한 Trial의 전체 적용값이 상세 화면, 복사본, 사용자 정의 폼, 최종 모델의 manifest에서 일치하는지 확인합니다.
- 튜닝은 [TuningContext](../../src/ai_backend/training/tuning_context.py)를 거쳐 학습·검증 월, 입력 폴더와 원본 Study를 확인합니다. 재개와 추천 설정 적용 시점에도 같은 지역을 사용합니다. 대전은 2026년 독립 테스트 월을 탐색에 포함하지 않습니다. 변경 후 `tests/test_regional_tuning.py`, `tests/test_regional_dashboard.py`, `tests/test_regional_workflow.py`에서 CLI·화면·자동 재학습을 검증합니다.
- 완료 Study는 서울의 경우 Drive 루트, 대전의 경우 `regions/daejeon/` 아래의 `tuning_studies/<study_uuid>/<share_digest>/`에서 읽습니다. 재학습 결과에 원본 Study·Trial과 데이터 버전을 연결하고 로컬 MLflow와 공유 모델에서도 같은 출처를 확인합니다. 자세한 팀원 작업 순서는 [두 PC에서 튜닝 결과 공유와 기본 설정 비교](guide.md#두-pc에서-튜닝-결과-공유와-기본-설정-비교)를 참고합니다.
- 기본 설정 대비 튜닝 개선율은 같은 알고리즘과 학습 데이터 조건에서 생성한 두 모델의 같은 독립 테스트 기록으로 계산합니다. 기본 실행 또는 원본 Trial 출처를 확인할 수 없는 경우, 평가 조건이 다른 경우와 기본 점수가 0인 경우를 구분합니다.
- 손실함수와 모델 선택 지표를 독립적으로 지정합니다. 모델 C의 전체 타깃별 유효 행에서 같은 후처리로 오차를 계산한 뒤 타깃별 점수의 산술평균을 최소화합니다. 선택 지표는 MAE(기본)·MSE·RMSE이며, 타깃 하나라도 표본이 없으면 종합 점수는 `null`입니다.
- 독립 테스트 월은 실제 학습·모델 선택에 쓰인 모든 월보다 뒤에 두고 새 평가로 기록합니다. 추천 Trial에서 가져온 설정은 최종 학습 조건을 바꿔도 원래 튜닝 검증 월(`tuning_validation_months`)을 최종 검증 월(`validation_months`)과 별도로 보관합니다. 독립 테스트 결과의 MLflow 지표·입력은 `test`로 구분합니다. 공정한 비교에는 월별 평가 데이터 체크섬, 정답·후처리 기준 및 타깃별 표본 수가 필요합니다.

- [60분 재고 기준 모델](../../src/ai_backend/training/inventory_benchmarks.py)은 현재 재고 유지와 평소 순반납량 반영입니다. 검증 월 시작 전 56일에서 같은 대여소·요일·정각의 1시간 대여·반납량을 평균냅니다. 10분 실적 여섯 칸을 모두 확보한 시간만 사용합니다. 세 방법은 양쪽 정각 실측과 과거 평균이 확보된 공통 표본에서 평가하고 재고 하한은 0대입니다.
- 기준별 60분 재고 MAE·RMSE·편향과 개선율은 `metrics.json`과 MLflow에 기록합니다. 개선율은 `100 × (기준 MAE − 모델 MAE) / 기준 MAE`이며 기준 MAE가 0이면 산출 불가입니다. 평가 대상 정각·대여소 수, 양쪽 실측 확보 수와 확보율, 비교에 사용한 공통 표본 수를 기록합니다. 시간대별 MAE와 표본 수는 전체 비교 결과와 함께 보관합니다.
- 모델과 설정 선택에 쓴 과거 검증 기간, 선택 후 성능을 확인하는 이후 과거 테스트 기간, 실시간 평가를 구분합니다. 실시간 평가에서는 예측값과 생성 시각을 먼저 저장한 뒤 실측을 결합합니다. 정각 재고로는 60분 뒤 정각 상태를 평가합니다. 30분 실측 오차와 구간 중 고갈·포화 평가는 해당 시점의 관측이 확보된 기간에 적용합니다.
- 부족·포화 기준을 확정하면 판정 기준 버전, 5단계 Macro-F1, 매우 부족·매우 포화 각각의 정밀도·재현율·표본 수를 함께 기록합니다. 마일리지 효과는 후보 선정·제안·참여·재고 변화와 비교 대상을 관측한 운영 평가에서 다룹니다.
- 워크플로우 상태 변경은 `WorkflowRecord`의 잠금 안에서 갱신하고, 정지 요청은 처리 경계에서 확인합니다. `stopping`은 실행 중인 상태입니다. 실제 종료 처리는 `execute_workflow`에서 수행합니다. 대여·반납 누적 통계 구조가 달라지면 `MonthlyCheckpoint.identity`의 `flow_statistics` 판본을 변경합니다. 순위용 `SELECTION_METRICS`와 표시용 `REPORT_METRICS`를 구분합니다. 평가 방식을 변경하면 버전과 입력 범위를 확인하고 `tests/test_workflow_stop.py`, `tests/test_model_c_metrics.py`에서 재개 결과를 검증합니다.

- 이어 실행의 이전 체크포인트는 로컬 모델과 지표의 검증·게시가 성공한 뒤에만 정리합니다. 모델은 실행 ID와 `fit_identity`, 검증 파일은 실행 ID와 대상 월을 확인합니다. 링크·Junction·다른 실행의 파일은 건드리지 않으며 정리 실패는 경고로 남깁니다. Drive 게시 재시도에는 완성된 로컬 모델을 사용합니다.
- 통합 워크플로우의 기록은 로컬 `data/workflows/`에 저장합니다. 정제·학습셋 생성·품질 확인은 월 단위로 실행하고 여러 학습 월을 한 모델 실행으로 묶습니다. 다시 실행할 때 입력과 출력 체크섬, 품질 기록, 모델에 기록된 데이터 ID를 확인합니다. 게시 실패는 동일 모델 ID로 재시도하며 완성된 공유 실행의 파일도 대조합니다.
- V3 실험은 `WorkflowRecord.experiment()`로 조회합니다. 지역별 로컬 `workflow.json`에서 `experiment`(명세 버전 1, 실험 ID, 그룹 ID, 제목, 설명)와 `request`(실행자, 학습·검증 월, 피처, 예측 시간, 알고리즘, 적용 설정과 탐색 조건)를 함께 저장합니다. 구버전 기록에 실험 정보가 없으면 기존 워크플로우 ID로 단독 실험을 식별하며 조회 때 파일을 수정하지 않습니다. 이 실험 ID는 MLflow 내부 실험 ID와 구분합니다.
- 워크플로우 CLI는 새 실행에 `--run-title`, `--run-description`, `--group-id`를 받습니다. 제목을 생략하면 생성일을 쓰며, 제목과 설명은 공유 모델과 MLflow에도 남으므로 비밀값을 입력하지 않습니다. 기본 그룹 ID는 해당 실험 ID입니다. 여러 실행을 묶으려면 동일한 그룹 ID를 지정합니다. `--resume`은 기존 명세를 유지합니다. 그룹 ID만으로 다음 실험을 자동 실행하지 않습니다.
- V3 로컬 대기열은 [WorkflowQueue](../../src/ai_backend/flows/workflow_queue.py)에서 관리합니다. 기본 DB는 `data/workflows/queue.sqlite3`입니다. 별도 경로를 쓰면 `create_workflow`에 넘긴 지역 분리 전 루트를 그대로 사용합니다. 한 루트에서 서울·대전은 한 번에 한 건만 처리하고 실험 명세와 진행 단계는 기존 지역별 `workflow.json`을 사용합니다. DB와 잠금 파일은 각 PC 로컬에 두고 Drive에 동기화하지 않습니다.
- `enqueue(job)`와 `enqueue_many(jobs)`는 등록 순서대로 저장합니다. 중복된 대기·실행 건이 있으면 묶음 전체를 취소합니다. `entries(region=..., group_id=..., status=...)`로 조회하고 대기 중인 건만 `cancel(entry_id)`로 취소합니다. 다시 등록할 때 이전 기록을 보존하고 맨 뒤에 새 항목을 추가합니다.
- 소비자는 `with queue.claim_next() as job:` 안에서만 해당 작업을 실행합니다. 대기 건이 없으면 `None`, 다른 소비자가 실행권을 보유하면 `FileExistsError`입니다. 미확인 정지 또는 첫 실패 중단이 있으면 `RecoveredOutcome`을 받습니다. 결과를 확인한 뒤 `queue.acknowledge((outcome.entry_id,))`로 해당 번호만 확인 처리하고 다음 실행권을 요청합니다. 실행 중에는 기존 안전 정지를 사용합니다. 재시작 뒤 `recover()` 또는 다음 실행권 요청 시 실제로 끝난 기록을 반영하고 종료 여부가 불분명하면 `interrupted`로 분리합니다. 중단된 실험을 자동 재학습하지 않습니다.
- [대기열 실행기](../../src/ai_backend/flows/workflow_runner.py)의 `run_queue`는 PC의 학습 실행권을 얻은 다음 등록 순서대로 한 건씩 `execute_workflow`에 전달합니다. 실험마다 독립된 Prefect 실행을 만들며 기존 검증과 모델 게시가 끝나야 다음 건을 시작합니다. 실행 중 추가한 실험도 처리하고 대기열이 비면 종료합니다. 종료 후 등록한 건은 실행기를 다시 시작해야 합니다. 로컬 웹의 **대기열 실행**, CLI와 Python에서 같은 실행기를 사용합니다. 단일 실험을 바로 실행하면 대기열을 거치지 않습니다.
- Python에서 `result = run_queue(queue)`로 받은 실패·정지 결과는 기본적으로 확인 전까지 남습니다. 결과를 출력하거나 저장한 후 `queue.acknowledge(result.pending)`을 호출합니다. 확인하지 않은 정지와 첫 실패 중단은 다음 실행에서 다시 보고되며 후속 실험은 대기합니다.

##### V3 대기열 CLI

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
- 비교표는 [로컬 실행 기록과 모델](../../src/ai_backend/flows/workflow_comparison.py)의 학습·검증 데이터 버전, 예측 범위, 정답 기준과 검증 표본 수를 대조합니다. 30분 수요 MAE와 서울의 60·120분 재고 MAE는 참고값입니다. 학습 단계 시간은 마지막 학습 단계의 경과 초이며 모델을 재사용했다면 비웁니다. 독립 테스트와 Drive의 다른 PC 기록은 포함하지 않습니다. 변경 후 `tests/test_workflow_comparison.py`와 `tests/test_workflow_runner_prefect.py`를 확인합니다.
- [피처 조합 실험](../../src/ai_backend/flows/feature_experiments.py)은 서울·대전 공통입니다. `--features`는 월별 학습셋 구성이고 `--training-features`는 비교에 사용할 피처 범위입니다. 후자를 생략하면 월별 묶음 전체가 범위입니다. 그중 `--vary-features`에 지정한 묶음만 바꾸고 나머지는 고정합니다. 지정하지 않으면 범위 전체를 바꿉니다.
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

## 코드별 회귀 검증

이 표는 코드와 테스트를 찾기 위한 색인입니다. 과거 정책의 동작도 회귀 대상으로 남깁니다.

#### 변경할 기능별 코드와 검증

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
| [A~G 검증과 재생](guide.md#ag-하루-검증과-저장-결과-재생) | `rebalancing/evaluation/scenarios.py`, `validation.py`, `recording.py`, `ui/scenario_workspace.py`, `ui/replay_map.js` | 일괄 실험과 `PRESETS`를 공유하고 기록은 검증에만 연결합니다. `rebalancing/test_recording.py`, `test_simulation_workspace.py`에서 시간순 복원·중단·변조·오프라인 재생을 확인합니다. |
| [비교·판정](guide.md#두-지도-비교와-시연-판정) | `rebalancing/evaluation/replay_comparison.py`, `comparison.py`, `holdout.py`, `rebalancing/experiments.py`, `ui/replay_compare.py` | 두 지도는 같은 조건의 하루 기록을 사용하고 판정은 일괄 결과에서 읽습니다. `rebalancing/test_replay_comparison.py`에서 분모와 재시도, 판본 불일치, 최종 시험 중단·재사용 차단을 임시 폴더로 검증합니다. 실제 시험일은 검수에 사용하지 않습니다. |
| [서울 전역 재배치 실험](../simulation/rebalancing.md) | `rebalancing/contracts/`, `rebalancing/engine/`, `rebalancing/adapters/seoul.py` | 엔진은 표준 라이브러리로만 실행합니다. 미등록 지점과 실제 외부 유출입을 구분하고 이동·보류·센터·트럭 수량까지 검사합니다. `tests/rebalancing/`의 계약·엔진·서울 입력·보존 테스트를 함께 실행합니다. |
| [서울 하루 성능 측정](../simulation/rebalancing.md#하루-실행과-성능-측정) | `rebalancing/benchmark.py`, `rebalancing/evaluation/` | 같은 입력으로 두 시나리오를 실행합니다. 합성 권역과 배차 가정을 명시하고 정각 실측 평가는 별도로 계산합니다. `tests/rebalancing/test_benchmark.py`, `test_seoul_inputs.py`로 확인합니다. |
| [FieldOps 작업량 계획](../simulation/rebalancing.md#fieldops-전체-계획과-부분-갱신) | `rebalancing/fieldops/goals.py`, `planning.py` | 2시간 기준과 10분 목표의 유효 시각, 기배정 잔량, 작업 중·도착 임박 보호와 고장 회수를 `tests/rebalancing/test_fieldops.py`에서 확인합니다. 확정 작업은 완료 시점에만 재고에 반영합니다. |
| [OR-Tools 차량 배차](../simulation/rebalancing.md#or-tools-차량-배차와-사건) | `rebalancing/fieldops/routing.py`, `vehicles.py`, `rebalancing/evaluation/fleet.py` | 배차 구현에서만 OR-Tools를 불러옵니다. `tests/rebalancing/test_vehicle_routing.py`의 T01~T06과 복수 차량, 센터 복귀, 작업 중 보호, 거리·실패 경계를 확인합니다. `--ortools` 보고서에서 차량별 적재, 수량 보존 및 센터별 미배정을 대조합니다. |
| [시민 대여·반납 선택](../simulation/rebalancing.md#시민-대여반납-선택과-마일리지-반응) | `rebalancing/engine/citizens.py`, `balance.py`, `events.py`, `rebalancing/evaluation/day.py` | 제안·수락·도착 시 거래·지급 승인을 구분합니다. 정책 비교 시 같은 날짜·이용 ID·방향·시드와 무상 재탐색 조건을 유지합니다. `tests/rebalancing/test_citizens.py`로 원래 사건 대체, 재고 경합, 자정 경계와 수량 보존을 확인합니다. |
| [마일리지 승인과 한도](../simulation/rebalancing.md#마일리지-승인과-한도) | `rebalancing/engine/mileage.py`, `core.py`, `rebalancing/evaluation/day.py` | 시나리오마다 새 원장을 만들고 센터 전체에서 공유합니다. 실제 거래 시점의 승인액만 비용으로 합산합니다. 개인별 원장은 로컬에 두고 집계만 보고합니다. `tests/rebalancing/test_mileage.py`로 중복·개인 한도·공동 예산·월 경계·복원을 확인합니다. |
| [비교 정책과 보상](../simulation/rebalancing.md#비교-정책과-보상) | `rebalancing/policies.py`, `engine/rewards.py`, `evaluation/fleet.py` | 같은 수요·재고·권역·시드에서 비교합니다. `tests/rebalancing/test_rewards.py`에서 첫 실패와 재탐색, 구간별 우회 시간, 센터 귀속과 손계산을 대조합니다. 차량 거리 검증은 `test_vehicle_routing.py`에 둡니다. 기준이 유효한 대여소·분과 불균형 항 제외 점수도 보고합니다. |
| [가변 관측·공동 행동](../models/reinforcement.md#가변-대여소-관측과-공동-행동) | `rebalancing/observations.py`, `joint_policy.py`, `fieldops/vehicles.py` | 정책에 결정 시각 이후의 사건을 노출하지 않습니다. 점수 계산만 나누고 전역 행동을 한 번에 확정합니다. `tests/rebalancing/test_joint_policy.py`로 비활성·신규 지점, 센터 연결, 입력 순서·묶음 크기 변경, 행동 제한과 확정 경로 잔량을 대조합니다. |
| [Gymnasium 환경](../models/reinforcement.md#gymnasium-환경) | `rebalancing/gym_env.py`, `evaluation/fleet.py` | 강화학습 의존성은 uv의 선택 그룹 `rl`에서 관리합니다. 엔진이나 기본 화면이 Gymnasium을 직접 가져오지 않도록 합니다. `uv run --locked --group rl pytest -q tests/rebalancing/test_gym_env.py`로 E/F 환경 검사, 초기화, 마스크, 144단계 종료와 조기 중단을 확인합니다. |
| [마일리지 모델 E](../models/reinforcement.md#모델-e-학습) | `rebalancing/mileage_model.py`, `mileage_training.py` | 학습일만 표준화에 사용합니다. 서울 보상은 한 시각에 한 번 계산하고 PPO 확률비는 활성 지점별로 제한합니다. `uv run --locked --group rl pytest -q tests/rebalancing/test_mileage_training.py`로 가중치 변화, 동일 시드, 종료 경계, 마스크와 차량 위임(`intervention=None`)을 확인합니다. |
| [공동 모델 F](../models/reinforcement.md#모델-f-학습) | `rebalancing/mileage_model.py`, `mileage_training.py`, `fieldops/workload.py` | 현재 `train_joint`는 9개 행동의 마스크를 수집·학습·추론에서 공유합니다. [신규 행동표](../models/reinforcement.md#마일리지와-트럭-공동-행동)의 15개 출력은 판본을 분리합니다. `test_mileage_training.py`로 적정 재고와 센터별 집계를, `test_vehicle_routing.py`로 긴급 작업, 이전 방문 유지와 부분 완료를 검사합니다. 정책 요청량, 신규 배정량, 성공한 상하차량을 구분하고 [RF.md](../operations/model-versions.md)에 결정사항과 미해결 문제를 갱신합니다. |
| [독립 트럭 T](guide.md#독립-트럭-t-학습) | `rebalancing/truck_partner.py`, `truck_inference.py`, `independent_run.py`, `ui/rl_training.py` | `test_truck_policy.py`에서 근무·위임·실제 작업 보상을 검사합니다. `test_independent_training.py`에서 서울과 대전의 저장·재개 및 T와 E0-A의 독립 결정을, `test_rl_workspace.py`에서 모델 선택과 학습 시작을 확인합니다. |
| [정책 저장과 재개](../operations/runbook.md#정책-저장과-재개) | `rebalancing/policy_checkpoints.py`, `mileage_training.py`, `gym_env.py` | 관측·행동이나 보상 규칙을 변경하면 저장 명세와 입력 검사를 함께 확인합니다. `test_policy_checkpoints.py`에서 날짜 경계 및 도중 재개, 연속 실행과의 일치, 손상·판본 변경 거부, 동일 추론을 검사합니다. `data/rebalancing_runs/`는 로컬 전용입니다. |
| [강화학습 관리 화면](guide.md#서울-강화학습-관리) | `ui/rl_workspace.py`, `rl_training.py`, `rl_runs.py`, `training_job.py` | 학습 실행은 기존 `TrainingJob`과 공유하고 `rl` 의존성은 작업 중에만 읽습니다. `tests/test_rl_workspace.py`로 중복 실행, 적용 지점·결측률, 저장 후 중단과 재개를 확인합니다. 화면 변경은 플랫폼 설계서에, 실험과 가정은 지역별 평가 보고서에 남깁니다. |
| [서울 A~G 검증](../experiments/plan.md#서울-ag-일괄-검증) | `rebalancing/experiments.py`, `evaluation/scenarios.py`, `supervised.py`, `comparison.py` | `tests/rebalancing/test_experiments.py`로 E·F 입력과 날짜 분리, G의 5분 중간 점검, 첫 실패와 재탐색 분리, 0분모, 일 예산과 지점 피해를 확인합니다. 정책 선정은 검증일만 사용하고 시험일은 남겨 둡니다. |
| [API 장애와 FieldOps 대조](../inference/architecture.md#fieldops-연동-시험과-실패-처리) | `api/probe.py`, `api/benchmark.py`, `Dockerfile.api` | Prediction 대역의 재시도·미발행·만료는 `tests/test_prediction_probe.py`, 공통 입력의 필요량·배정량은 `tests/rebalancing/test_fieldops_contract.py`로 검사합니다. 로컬 배차 시간과 실제 Java 서비스 검증 결과는 구분합니다. |
| [지자체 통합 API 계약](../inference/architecture.md#지자체-통합-api-계약) | `api/main.py`, `prediction_input.py`, `prediction_output.py` | ID를 문자열로 보존하고 배열 위치로 대여소를 결합하지 않습니다. `tests/test_prediction_api.py`에서 명세 예시, 두 계획 유형, 소속·순번·유효 기간과 0대·미수신·미지급을 구분합니다. 실제 추론은 `create_app`에 연결합니다. |
| [서울 전체 계획](../inference/architecture.md#서울-full_plan-로컬-검증)과 [목표 갱신](../inference/architecture.md#truck_targets-요청) | `api/full_plan.py`, `api/prediction_input.py`, `api/seoul.py`, `rebalancing/evaluation/supervised.py` | 예측은 지자체·날짜별로 구분합니다. 공동 정책은 서울 검증 지점·센터 조합과 `observations.inactive_reason`을 확인합니다. 갱신은 `currentPlan`의 ID와 기준을 유지하고 모든 정책 지원 지점의 목표를 돌려줍니다. `tests/test_full_plan.py`로 복구·만료·현황 누락·차량 0대, `tests/rebalancing/test_experiments.py`로 A~G 기본 시각을 확인합니다. |
| [서울 과거 평균](../simulation/rebalancing.md#예측기-선택) | `rebalancing/adapters/seoul_average.py`, `api/seoul.py`, `ui/rl_training.py` | 계산이 바뀌면 `AVERAGE_VERSION`을 갱신합니다. `tests/rebalancing/test_predictors.py`로 표본 가중치, 0건과 미관측, 월말과 예측기 선택을 검사합니다. 모형 로딩 실패 시 예측기를 임의로 바꾸지 않습니다. |
| 시뮬레이션 수요 예측 | `rebalancing/predictors.py`, `rebalancing/adapters/seoul_average.py`, `preprocessing/rental_profile.py` | `DemandPredictor`에 맞춰 구간별 수요를 반환합니다. 적용 월 이전 자료만 사용하고 누락과 관측 0건을 구분합니다. `rebalancing/test_predictors.py`와 `test_monthly_feature_selection.py`의 평소 이용량 테스트를 확인합니다. |
| 적정 재고와 실적 갱신 | `rebalancing/engine/inventory.py`, `rebalancing/engine/network.py`, `rebalancing/contracts/state.py` | 2시간 재고 기준과 10분 재고 전망을 구분합니다. 실제 모의 운행에 성공한 시민의 대여·반납만 최근 실적에 넣습니다. `rebalancing/test_inventory.py`, `rebalancing/test_seoul_inputs.py`에서 계획 만료·자정·결측을 검사합니다. |

## 화면 검수와 상태 전환

### 공통 학습셋 화면 검수

**성능 검증 → 모델 상세정보 → 학습 시간과 자원 사용량**에서 모델 C의 데이터 준비, 구간별 학습 또는 복원, 검증, 저장 전 확인을 비교한다. 시간은 이번 실행에 한하며 최종 파일 쓰기, MLflow 내보내기와 Drive 게시는 제외한다. 메모리는 하위 프로세스를 포함한 RSS 합계의 관측 최댓값, 디스크는 임시 폴더가 있는 볼륨의 최소 여유 공간이다. Drive에 새로 게시할 때는 단계별 시간과 메모리 사용량을 공유하고 디스크 여유 공간은 로컬 명세에만 남긴다. 기존 모델에 기록이 없으면 표를 생략한다.

**워크플로우 → 시계열 교차검증**에서 미리 생성한 공통 학습셋의 첫 학습·검증 기간과 2~12회 검증을 선택한다. 검증 길이만큼 서울은 학습·검증 기간을 함께 이동하고, 대전은 학습 기간을 고정해 2025년 하반기 검증 구간만 나눈다. 튜닝을 끄고 같은 설정과 피처를 유지한다. 모든 검증 구간이 정책 학습 및 독립 시험 전에 끝나는지 미리보기에서 확인한 뒤 대기열에 등록하고 실행한다. 실험별 성능 비교에서 회차별 점수와 모든 회차 완료 후 산술평균·최댓값을 확인한다. 일부 회차가 실패하면 전체 평균을 표시하지 않는다.

**학습** 또는 **워크플로우**에서 공통 학습셋과 기간을 선택하고 **월별 품질 비교**를 펼친다. 묶음별 결측률과 타깃별 정답 확보율은 월별 피처 행이 분모다. 묶음 전체가 비어 있는 행과 피처 행 자체가 없는 날짜는 분리한다. 정책을 바꾸면 해당 정답 파일의 값으로 바뀌어야 한다. 기간 경계 제외 전 수치이므로 최종 학습 표본 수는 학습 기록에서 확인한다.

기간 생성은 월 저장과 필요한 공유를 마쳐야 완료 수가 증가한다. **현재 월 완료 후 중단**을 누르면 다음 월 앞에서 멈춘다. 같은 화면의 **이어 생성**은 완료했던 월부터 원본 판본과 로컬 파일을 재검증한다. 공유 대상의 Drive 사본이 없으면 다시 게시하고, 판본이 충돌하면 해당 월에서 중단한다. 진행률과 신규·재사용 수는 재확인한 월을 포함해 이번 실행 기준으로 집계한다. 브라우저 재접속·조건 변경 후에는 같은 판본과 기간으로 다시 생성해 기존 월을 검증하고 재사용한다. 소요 시간과 누적 파일 크기는 현재 실행 기준이다.

**성능 검증 → 서울 Q04**에서 이용량 집계 시작 월과 평가 시작·종료 월을 입력한다. 집계 시작은 평가보다 앞서야 한다. 같은 달 평가도 가능하다. 예를 들어 2023-10, 2024-04, 2024-06으로 생성하면 2023년 10월부터 2024년 3월까지의 이용량으로 그룹을 정하고 4~6월을 채점한다. CLI에서도 `uv run --locked python -m ai_backend.training.q04 "$drive" --train-start 2023-10 --start 2024-04 --end 2024-06`으로 지정한다. 기본값은 기존 2025년 하반기 평가다.

1. 서울과 대전을 각각 선택한다. **데이터 목록·생성 → 기간 선택**에서 **월별 공통 학습셋**을 켜고 판본 번호와 기간을 정한다. **공통 피처 확인** 후 월별 입력 준비 상태를 펼친다. 한 달에만 없는 입력도 목록에 남아야 한다. 필수 자료가 빠진 달이나 손상된 파일은 원인을 확인한다.
2. **선택 기간 데이터셋 생성** 후 월별 **학습셋 품질**을 펼친다. 피처 행이 없는 날과 열별 전체·일부 결측일을 구분한다. 같은 판본을 다시 선택했을 때 기존 파일이 유지되는지 확인한다.
3. **학습**에서 같은 판본을 고른다. 기간을 지정하고 서울은 추정 0건 체크를 바꾸거나 대전은 A·B·C를 전환한다. 기본값 T01·A와 변경 후 유효 표본, 추정 구간, 메모리 예상을 확인한다. 검증 월 하나에 근거가 없으면 월과 사유가 표시되고 추정 정책 실행이 차단되어야 한다. 첫 두 달을 학습하고 마지막 달을 검증하는 조건에서 첫 달만 해제한다. 보유율과 자동 선택이 갱신되고, 상세에서 열별 유효 건수와 결측 기간을 볼 수 있어야 한다. 학습 값이 없는 묶음은 선택할 수 없다. 검증 값만 없는 묶음은 직접 선택 시 경고를 확인한다.
4. **워크플로우**에서 같은 조건을 확인한다. 정답 정책 변경 후 이전 미리보기를 등록할 수 없어야 한다. 새 미리보기의 정책과 게시 중단 후 재개한 Study의 정책을 대조한다. 파일을 처음 만들 때는 자동 선택을 사용한다. 생성 후에는 직접 선택과 비교 실험이 가능하다. 일부 결측 묶음을 직접 선택하고 Optuna 스위치를 바꿔도 선택이 유지되어야 한다. 비교 모드로 바꾸면 양쪽 모두 온전한 묶음만 후보가 된다.
5. 저장 모델 설정을 불러온 뒤 기간을 바꾼다. 선택한 묶음을 사용할 수 없으면 시작을 막는다. 기간을 되돌리면 해당 묶음이 복원되고, **사용 가능한 피처만 적용**을 누르면 누락된 묶음을 제외하고 시작할 수 있어야 한다. 대전과 서울을 전환해 다른 지역의 기간·묶음이 섞이지 않는지 확인한다. 새 판본의 품질표가 없거나 바뀐 경우 미확인 안내를 확인한다.

### V3 서울·대전 통합 검수

**학습 → 학습 피처**와 **워크플로우 → 실험 미리보기**에서 120분 모델의 월별 고정·모의 실적·외부 자료 묶음 수를 확인한다. 강화학습 안내는 지도학습의 피처 선택을 변경하지 않는다. 자동 선택 결과가 아직 없으면 미확인으로 표시한다.

**성능 검증 → 강화학습 후보만**은 지역과 예측 시간, 저장 모델이 실제로 쓴 열을 기준으로 필터링한다. **강화학습 → 제외 사유 확인**에서 120분 미충족·출처 미등록 열과 모델 파일 읽기 실패를 구분한다. 기간상 첫 후보는 학습·검증·튜닝·재학습·피처 선정에 쓴 마지막 달의 다음 달이다. 실행 전에는 [월별 자료와 관측 마감](../simulation/rebalancing.md#모델-c-동적-추론)도 확인한다. 운영 API의 지원 범위는 별도로 검증한다.

서울과 대전에서 각각 **성능 검증 → 저장된 학습 설정 → 이 모델 설정으로 새 학습**을 누른다. 같은 지역의 학습 탭에서 원본 실행 ID, 파라미터, 피처 선택을 확인한다. **학습 피처**에서 피처를 추가·제거하고 요약과 예상 메모리가 갱신되는지 확인한다. **기본 설정**이나 **Optuna**를 거쳐 **사용자 정의**로 돌아오면 수정한 피처가 유지되어야 한다. 같은 모델 설정을 다시 불러오면 원본 피처가 적용된다. **원본 피처로 되돌리기**는 수정한 파라미터를 유지하고 피처만 복원한다. 새 조합으로 학습하면 새 모델에만 변경된 선택이 기록된다. 복사만으로 학습이 시작되지 않아야 한다. 지역을 바꾸면 이전 지역의 설정이 남지 않아야 한다.

공통 학습셋에서 전체 열로 학습한 모델을 불러온다. **원본 전체 피처**는 결측 열을 유지하고 **자동 선택**은 선택 기간의 보유율에 따라 묶음을 좁힌다. 자동 선택 후 **원본 피처로 되돌리기**를 눌러 전체 열로 복원되는지 확인한다.

공유 학습셋에서 피처를 수정한 뒤 Drive 조회 실패와 복구를 재현한다. 같은 지역·경로·학습셋으로 돌아오면 수정한 조합이 유지되어야 한다. **사용 가능한 피처만 적용**으로 제외한 항목은 다시 묻지 않는다. 장애 중 로컬 월을 골랐다면 그 선택이 우선한다.

LightGBM 모델의 월 피처를 계절로 바꾸고 계절 데이터가 없는 기간을 선택한다. XGBoost로 전환했다가 LightGBM으로 돌아와도 누락 경고와 학습 차단이 유지되어야 한다. 계절 데이터가 있는 기간으로 돌아가면 계절 피처가 복원되는지 확인한다.

같은 월별 학습셋으로 전체 피처와 직접 선택 모델을 각각 게시한다. 다른 PC의 V3 **성능 검증**에서 두 모델이 모두 보이고 재검증되는지 확인한다. 구버전 목록에는 새로 게시한 직접 선택 모델이 표시되지 않아야 한다.

서울·대전 저장 모델에서 **실시간 실측 재고 · 독립 검증 → 공유 평가셋 새로고침**을 누른다. 선택한 지역과 재고 판본, 월, 모델의 입력 열과 조합이 맞는 제한 평가 항목만 표시되는지 확인한다. **실측 재고 검증 실행** 후 입력 결측 건수와 비율, 시간별 채점률, 같은 표본의 재고 MAE와 재고 유지 MAE를 확인한다. 다른 판본을 선택하면 이전 점수를 지운다.

서울 CLI 기본 학습셋에서 강수형태 원본이 없는 달을 학습 월이나 검증 월로 선택한다. **학습 피처 → 직접 선택**에는 선택 기간에 공통으로 있는 피처만 보여야 한다. 월별 생성 직후 다시 그린 체크박스를 조작하고, 대기열 실행 중 지역을 바꿔도 완료 후 현재 지역 학습셋이 갱신되는지 확인한다.

일반 학습 탭에서 월·주말·계절을 포함한 학습셋을 선택한다. **학습 피처 → 직접 선택**에서 계절을 빼고 요약과 메모리 예상이 갱신되는지 확인한다. 학습셋 새로고침 후 선택이 유지되고, 학습한 모델에는 월·주말과 필수 입력이 남아야 한다. 같은 원본을 다시 선택해 **전체 피처**로 학습하면 계절도 포함된다. 다른 지역이나 예측 시간으로 전환하면 새 데이터의 전체 피처로 시작한다.

[피처 비교 빠른 시작](guide.md#v3-피처-비교-빠른-시작)의 월·주말 고정, 계절 비교 예시를 사용한다. 검수에는 테스트용 작업 경로와 공유 폴더를 사용한다.

| 조작 | 기대 결과 |
| --- | --- |
| 서울에서 120분을 선택하고 계절을 비교 대상으로 지정 | 미리보기에 월+주말, 월+주말+계절의 2개 실험이 표시된다. 튜닝을 끄면 모델 12개다. |
| 서울 실험을 등록하고 대전으로 전환 | 대전의 기간과 공통 피처를 다시 확인한다. 서울의 등록 내역은 이 PC의 대기열에 남는다. |
| 대전에서도 같은 조합을 등록하고 대기열 실행 | 등록한 순서대로 총 4개 실험이 진행된다. 지역을 바꿔도 중복 실행되지 않는다. |
| 두 지역의 비교표를 번갈아 조회 | 각 지역에서 해당 그룹의 2개 결과만 보인다. 대전에서 서울의 실측 재고 점수가 보이지 않아야 한다. |
| 다른 PC에서 게시한 모델 조회 | 성능 검증 탭의 그룹 필터로 모델을 찾고 제목, 실험 ID와 선택 피처를 대조한다. 원래 PC의 대기열은 복제되지 않는다. |

아래에는 기존 V2 학습 화면 시안과 V3 워크플로우 검수 항목을 함께 정리했다.

2026-12-07에 확인한 「재배치 예측 정책 설계」 채팅의 마지막 답변(“모델 학습 페이지 UI 예시좀 알려줘”)을 요약했다. 아래의 월, 파라미터, 점수는 시안을 이해하기 위한 예시다. 실제 학습셋 수와 성능은 선택한 데이터 및 실행 기록에서 읽는다.

### 학습 전 예상 메모리 확인

1. **학습**에서 월별 학습셋과 학습 월, 검증 시작·종료 월을 고른다. 실행 요약의 **학습 전 예상 메모리**에서 모델 한 개의 입력 규모, 가용 RAM, 임시 디스크 여유를 확인한다. 새로고침으로 선택을 유지한 채 다시 계산한다.
2. 피처를 바꾸거나 월을 빠르게 추가·해제하면 마지막 선택의 값만 표시된다. 월 선택을 취소하면 이전 예상량도 사라진다. RAM이나 디스크 경고가 있어도 실행 여부는 사용자가 정한다.
3. **워크플로우**에서는 단일 실험의 조건을 정하거나 비교 조합의 **실험 미리보기**를 누른다. 여러 조합 중 가장 넓은 입력을 사용한다. Optuna Trial 수를 늘려도 같은 조합의 한 모델 입력량은 바뀌지 않는다.
4. 아직 생성되지 않은 월이 포함되면 파일 준비 안내가 나온다. 생성 후 워크플로우의 실행 기록에서 **학습 직전 예상 메모리**를 확인한다. 계산 기준은 [작업 가이드](guide.md#학습-전-예상-메모리)에 정리했다.

### 기간별 데이터셋과 워크플로우 확인

1. **데이터 목록·생성 → 기간 선택** 또는 **워크플로우**에서 학습과 검증의 시작·종료 월을 정하고 **공통 피처 확인**을 누른다. 두 구간의 월 수가 맞는지, 검증 월에만 없는 피처가 선택 불가 목록에 표시되는지 확인한다.
2. 학습과 검증이 겹치거나 대전의 분할 기준을 벗어나면 실행할 수 없다. 조회 중 기간이나 예측 시간을 바꾸면 이전 결과가 뒤늦게 나타나지 않아야 한다.
3. 데이터 탭에서 검증 기간을 끄면 지정한 한 구간만 생성한다. 동일한 기간을 재실행하면 기존 월을 검증하고 재사용한다. 워크플로우에서는 생성 후 학습·검증까지 이어진다.
4. 워크플로우에서 실험 제목과 설명을 입력하고 실행 기록과 최종 모델에서 확인한다. 제목을 비운 새 실행은 생성일이 표시된다. 같은 제목으로 두 번 실행해도 각각 별도 기록으로 남아야 한다. 중지 후 입력란을 바꾸고 **이어 실행**을 눌렀을 때 기존 제목·설명과 학습 조건이 유지되는지 확인한다.

### 워크플로우 피처 조합과 대기열 확인

1. 서울 또는 대전에서 공통 피처를 확인하고 월·계절·주말을 월별 학습셋에 포함한다. **단일 실험 · 선택 피처**에서 월만 선택하면 학습에는 필수 입력과 월만 사용하고 월별 학습셋의 구성은 유지한다.
2. **비교 · 모든 조합**에서 세 피처를 학습 범위로 두고 계절과 주말만 비교 대상으로 지정한다. 월이 고정 피처로 표시되고 120분 설정의 **실험 미리보기**에 실험 4개, 모델 24개와 각 조합의 입력이 보여야 한다. 미리보기만으로 실행 기록이 생기지 않아야 한다.
3. 기간이나 피처, 제목, 학습 설정을 바꾸면 이전 미리보기가 사라져야 한다. 다시 미리 보고 **대기열에 등록**을 연속으로 눌러도 한 묶음만 등록되는지 확인한다.
4. 화면을 다시 열고 **이 PC의 대기열**에서 서울·대전 대기 건수를 확인한다. 한 건을 취소하고 **대기열 실행**을 누르면 남은 작업이 지역 구분 없이 등록 순서대로 실행된다. 대기 또는 실행 중인 기록은 **이어 실행**할 수 없다. 다른 화면에서 먼저 등록했다면 기존 화면과 CLI에서 직접 재개를 시도해도 실행 차수와 대기 순서가 유지돼야 한다.
5. **첫 실패에서 대기열 멈추기**를 켜면 첫 실험 실패 후 나머지 실험은 대기로 남는다. 실행 중인 실험을 중지하려면 해당 지역에서 실행 기록을 열고 중지를 예약한다.

6. 안전 정지가 접수된 직후 실행기가 종료되면 다시 열고 **대기열 실행**을 누른다. 이전 정지 결과가 반영되고 다음 실험은 대기 상태여야 한다. 다시 실행해야 다음 실험이 시작된다.

7. 첫 실패에서 멈춘 뒤 최종 결과를 표시하기 전에 화면이 닫히면 다음 실행에서 실패를 다시 알려야 한다. 요약 표시와 목록 갱신을 마친 뒤에만 결과를 확인 처리한다.
8. 정지 요청 후 프로세스가 끊겨 종료를 확인할 수 없으면 **정지 요청 · 종료 미확인**으로 표시한다. 정지 기록이 확정된 경우에만 **정지 완료**로 표시한다.
9. 기존 대기열 DB를 읽을 수 없으면 **대기열 실행**을 비활성화하고 오류 코드와 [대기열 DB 복구](../operations/runbook.md#대기열-db-복구) 안내를 표시한다. 복구 후 새로고침해 대기 순서와 정지 요청이 유지되는지 확인한다.
10. 임시 대기열에서 대전의 미완료 그룹 명세만 손상된 경우 **대전 실험 그룹 복구 보류**와 서울 대기 건이 함께 보여야 한다. 서울 대기 건을 취소하고 이전 안전 정지 결과를 확인한다. 브라우저가 결과를 확인한 뒤에도 대전 경고는 유지되고 손상된 그룹은 등록되지 않아야 한다.

### 피처 조합별 Optuna와 공유 결과 확인

1. 워크플로우에서 계절과 주말의 전체 조합, 120분 예측, Optuna 5회를 선택한다. 4개 조합에 후보 5회와 최종 학습 1회, 모델 6개를 곱해 최대 144회로 표시되는지 확인한다.
2. 조합별 Study에서 추천한 설정을 복사한 뒤 학습 탭에서 선택 피처가 유지되는지 확인한다. 필수 입력만 쓴 조합과 전체 피처 조합을 구분한다.
3. 공유 모델을 불러온 후 **성능 검증 → 실험 그룹**에서 같은 그룹의 모델만 남는지 확인한다. 모델 상세의 실험 ID와 선택 피처를 원래 실험과 대조한다. 전체 실험 그룹으로 돌아오면 이전 모델도 보여야 한다.

### 실험별 성능 비교 확인

1. 워크플로우에서 같은 그룹의 실험을 둘 이상 등록한다. **실험별 성능 비교**에서 대기·실패·취소 기록을 남기고 검증이 끝난 실험부터 점수를 채운다. 지역을 바꾸면 해당 지역의 그룹만 보여야 한다.
2. **순위 지표**를 MAE에서 MSE 또는 RMSE로 변경한다. 전체 구간 대여·반납 지표의 평균과 순위가 갱신되고, 30분 수요 및 서울 실측 재고의 MAE 열은 유지되는지 확인한다.
3. **기준 실험**을 변경한다. 기준 오차가 2이고 실험 오차가 1이면 +50%, 반대로 선택하면 −100%다. 같은 제목의 실행도 번호로 구분한다. 기준 오차가 0이면 개선율을 표시하지 않는다.
4. 학습·검증 월별 데이터 버전이나 검증 표본 수가 다른 기록은 개별 점수만 보여준다. 모델과 지표의 실행 ID가 다르거나 기록된 실험 ID·그룹 ID가 대기열과 다르면 해당 행에 확인이 필요하다고 표시하고 순위에서 제외한다.

### 성능 검증의 지표와 평가 범위 확인

1. **성능 검증 → 모델 비교**에서 저장된 선택 지표가 RMSE인 기록을 고른 뒤 비교 지표를 MAE로 바꾼다. 순위와 이용량 차트가 바뀌어도 전체 표본과 구간별 MAE·MSE·RMSE·WAPE·R²·Bias 열은 유지되어야 한다.
2. **월별 대여·반납 지표와 표본**을 열고 30분은 2개, 60분은 누적 포함 6개, 120분은 누적 포함 10개 대상을 확인한다. 유효 표본과 후보 수, 확보율을 확인한다. 이전 기록의 미계산 값과 분모가 0인 산출 불가 값을 구분하고 음수 R² 및 Bias의 부호를 확인한다.
3. 서울에서 실측 재고를 선택해 60분과 120분을 전환한다. **월별 재고 실측과 공통 표본**에서 후보·실측·공통 표본을 대조한다. 한 달만 조회에 실패한 경우 해당 월과 실패 사유가 표시되고, 다른 달의 점수가 전체 기간 완료로 보이지 않아야 한다. 대전에서는 실측 재고 선택지와 결과가 없어야 한다.
4. 요청 월 일부가 누락된 평가와 정답 정책이 다른 평가를 선택한다. 개별 기록은 조회할 수 있고 함께 순위를 매기지 않아야 한다. 워크플로우 비교의 서울 재고 점수는 표본이 없는 월이 섞이면 ‘부분’으로 표시하고 대여·반납 순위와 구분한다.
5. 유효 표본 수가 같고 후보 수가 다른 두 모델과 후보 수가 미기록된 이전 모델을 함께 선택한다. 선택 순서에 관계없이 개별 점수는 유지되고 순위와 개선율은 숨겨져야 한다. 이전 모델과 한 모델만 선택하면 나머지 비교 조건이 같은 경우 순위가 표시되어야 한다.

### 보유 데이터 새로고침 확인

1. **데이터 목록 및 생성**에서 공유 Drive를 연결하고 지역을 선택한다. 연결 상태 옆에 목록 갱신 여부와 조회 시간이 보이는지 확인한다.
2. 같은 설정으로 1분 안에 화면을 다시 연다. 원본·정제 목록을 재사용하더라도 새로 게시된 학습셋과 사용자 피처는 표시돼야 한다.
3. 임시 Drive에 월별 파일을 추가하고 **목록 새로고침**을 누른다. 기존 한글 항목의 파일 수와 수록 기간이 갱신돼야 한다. 선택한 파일을 삭제하고 다시 조회하면 사라진 파일의 상세가 남지 않아야 한다.
4. 대전으로 전환한 뒤 서울 전용 파일이 보이지 않는지 확인한다. 공휴일은 두 지역에서 조회할 수 있어야 한다.
5. 서울 대여 집계 폴더의 조회만 실패하면 연결과 다른 공유 목록은 유지하고, 대여 입력 경고를 표시하며 월별 생성을 막는다. 권한 복구 후 다시 열면 해당 월을 선택할 수 있어야 한다.

### 서울 월별 생성 진행률 확인

서울 10분 대여 집계 경로만 잘못된 경우에는 **Drive 연결됨**과 **서울 월별 생성 불가**가 함께 표시된다. 다른 공유 자료와 기존 학습셋은 계속 조회할 수 있다. 경로를 복구하고 **목록 새로고침**을 누르면 경고가 사라지고 **생성할 월**에 해당 월이 다시 표시되는지 확인한다.

1. 서울에서 생성하지 않은 월·피처 조합을 고르고 **월별 데이터셋 생성**을 누른다. 실행 중에는 중복 클릭과 월·지역 변경을 막는다.
2. 피처와 정답 단계마다 완료한 대여소 수, 전체 대여소 수, 완료 배치 수, 해당 단계의 퍼센트와 실행 경과 시간을 확인한다. 피처는 적용 기준판, 정답은 거래와 운영 근거에 따라 대상 대여소 수가 달라질 수 있다. 마지막 배치가 작아도 완료 시 100%가 된다.
3. 입력 확인·품질 검사·저장은 단계로 표시한다. 완료 시 행 수와 Drive 게시 여부를 구분한다.
4. 배치 도중 오류가 나면 실패 단계, 마지막 완료 수와 원인 메시지가 유지되고 생성 버튼이 다시 활성화되는지 확인한다. 첫 배치에서 실패하면 빨간 막대가 표시되고 완료 수와 진행률 문구는 0곳·0%로 남는다. 이후 배치에서 실패하면 완료한 비율만큼 빨간 막대를 표시한다. 부분 결과는 목록에 나오지 않아야 한다. 재시도는 해당 월의 시작부터 진행한다.

### 서울 N-D 이웃 피처 선택 확인

서울 **데이터 목록·생성 → 사용 가능 입력**에서 10분 실적과 해당 매핑이 있는 월에 N-D의 SD·OD·DC가 각각 기본 해제로 표시된다. 기존 직전 이용량 정제 파일이 없어도 해당 항목을 선택할 수 있다. 각 체크박스 아래에서 입력 파일과 열 설명을 확인한다. 전월 파일이 없으면 월초 첫 1시간의 제약을 보여 준다.

**워크플로우 실행 → 추가 피처**에서도 세 항목을 따로 선택한다. SD·OD는 각 10열, DC는 방향을 나눠 14열이다. 전체 매핑 수와 참여 수는 음수가 될 수 없고 참여 수는 전체 매핑 수를 넘지 않는다. 참여 수가 0인 구간의 합계는 결측이다. 기존 SD·OD·DC 및 자기 대여소 T4와 함께 선택해도 각 피처가 한 번씩 생성된다. 대전에는 해당 항목을 표시하지 않는다.

### 서울 P-F 피처 선택 확인

서울 **데이터 목록·생성 → 사용 가능 입력**에서 과거 10분 거래 이력이 있는 달에 **P-F · 평소 10분 대여·반납량 (8·16주 가중평균)**이 기본 해제로 표시된다. 이전 월 파일 목록과 대여·반납 두 열의 설명을 확인한다. 전월 또는 이력 중간 월이 없으면 해당 사유를 표시한다. 기존 평소 이용량과 T4를 함께 선택해도 각 열이 별도로 생성된다. **워크플로우 실행 → 추가 피처**도 같은 이름을 쓴다. 대전 목록에는 표시하지 않는다.

### 서울 T4 피처 선택 확인

서울 **데이터 목록·생성**에서 월별 10분 집계가 있는 달을 선택한다. **사용 가능 입력**의 T4 체크박스는 기본 해제이며 직전 10·30·60분별 대여 합계·반납 합계·거래 발생 구간 수 9개 열과 설명을 표시한다. 전월 파일이 없으면 월초 안내를 표시한다. **워크플로우 실행 → 추가 피처**에서도 같은 항목을 선택할 수 있다. T4만 선택해 생성한 결과와 기존 직전 이용량을 함께 선택한 결과를 구분한다. 대전에서는 T4를 노출하지 않는다.

## 실행 비용 측정과 최적화

[이슈 #73](https://github.com/MoDuTa/ai-backend/issues/73) · 최신 비교 기준 `3fd4fc8f` · 2026-12-23

### 공유 기록에서 확인한 범위

서울 공유 모델의 manifest, metrics와 MLflow 내보내기 기록을 대조했다. 시간은 `duration_seconds`, 표본은 검증 첫 30분 대여 건수다. 아래 60분 모델은 14열, 120회, 2025년 검증이다.

| 실행 ID 끝자리 | 학습과 정답 | 초 | 표본 | 평균 MAE / RMSE | 60분 누적 대여 / 반납 MAE |
|---|---|---:|---:|---:|---:|
| 560c6146 | LightGBM 2023 기록 | 4,631 | 13,591,089 | 1.6897 / 2.5960 | 3.2997 / 3.3135 |
| 70183cb5 | LightGBM 2023~24 기록 | 5,236 | 13,591,089 | 1.6453 / 2.5065 | 3.1665 / 3.1415 |
| 3a180b89 | XGBoost 2023~24 기록 | 2,756 | 13,591,089 | 1.6585 / 2.3546 | 3.1011 / 3.0648 |
| 7907f73e | LightGBM 2023~24 추정 포함 v1 | 20,844 | 112,212,370 | 0.7949 / 1.4604 | 1.3263 / 1.3015 |

같은 기간의 기록 기반 두 모델은 절대오차·학습률 0.1과 제곱오차·0.3을 각각 썼다. 재고 표본은 둘 다 0이다. v1은 첫 타깃 표본이 8.26배이고 재고는 2개월만 채점됐다. 3월에는 DuckDB 7.4 GiB 한도에서 블록 할당이 실패했다. 당시 단계별 비용은 미측정이다. v2는 추정 근거의 4주 경계까지 검사하므로 판본을 분리한다.

12월 18일의 120분 기록 기반 두 실행은 2025.01 학습, 07 검증, 22열이다. LightGBM 5회(`cfbfb477`, 278초)와 Random Forest 100개(`fee600f3`, 852초)는 재고 경고 없이 각각 60분 2,046,356건, 120분 2,043,574건을 채점했다. 재고 MAE는 순서대로 60분 1.5253 / 1.7471대, 120분 2.4850 / 3.2553대다. 한 달 결과이며 학습 예산이 다르다. 대전은 [예비 실험 기록](../experiments/reports/daejeon-supervised.md)을 참고했다.

### 비용이 발생하는 위치

- 월별 입력은 검증 사본과 판본을 확인하고 DuckDB로 경계 밖 정답을 가린다. 대기열 캐시는 동일 분할·판본·열을 확인한 결합본을 재사용한다. 학습 월로만 범주를 결정한다. 원본 해시 확인과 검증 사본은 공유 입력 교체를 탐지하는 비용이다.
- 일반 학습은 타깃마다 워커를 시작하고 모델을 저장한다. LightGBM과 Random Forest는 타깃별 가용 행을 메모리맵에 채운다. XGBoost는 QuantileDMatrix를 여러 번 순회한다. 마지막 reset에서 열린 미사용 DuckDB 쿼리를 없앴다. CatBoost는 TSV와 별도 Pool을 쓴다. 타깃을 합치면 유효 행, 정책 C 가중치, 최대 메모리가 달라질 수 있다.
- 저장 모델 채점은 월별로 모델을 하나씩 복원해 같은 행 순서로 파일에 예측한다. 서울 30분과 대전은 경계 검사 후 유효 정답이 하나라도 있는 결합본만 읽는다. 서울 60·120분에서는 거래 정답이 없는 정각도 필요하므로 원본 키를 유지한다. 일반 캐시를 합친 뒤 변환 입력 파일을 해제한다. Q04는 원본으로 예측한 뒤 고정 키로 연결한다.
- 서울 재고는 대여소 200곳씩 후보 중복을 검사하고 시작·종료 시각을 맞춘다. 분할마다 파일을 조회하고 120분 구성에서는 60·120분을 각각 집계한다. 실제 월별 읽기량과 DuckDB 임시 디스크 피크는 학습 PC에서 확인한다. 월별 체크포인트, 검증 표본, 최소·최대 자료 시각과 공유 제한을 유지한다.
- Study는 동일 입력을 한 번 준비한 뒤 순차 실행한다. Trial마다 모든 타깃의 학습 입력 구성·학습·배치 채점이 필요하다. 메모리 내 모델로 평가하므로 일반 검증 캐시 최적화는 Trial 시간에 포함되지 않는다. Trial에는 재고·진단 곡선·최종 모델 게시 비용이 없다. XGBoost의 쿼리 절감은 일반 학습과 Trial 모두에 적용된다.

### 최신 V3 공통 학습셋 비교 (2026-12-23)

[평가지표 확장](https://github.com/MoDuTa/ai-backend/pull/75)과 [공통 학습셋](https://github.com/MoDuTa/ai-backend/pull/78)을 포함한 `3fd4fc8f`를 A, 여기에 `model_c_metrics.py`와 `xgboost_adapter.py`의 최적화를 적용한 버전을 B로 두었다. 두 버전 모두 같은 커밋의 소스 사본에서 실행했다. 아래 결과와 이전 기준 측정은 표본과 코드가 달라 직접 비교하지 않는다.

- Windows, uv Python 3.13.18, 같은 잠금 파일, DuckDB 2GB, XGBoost CPU hist, 스레드 1, 시드 42, 제곱오차, 학습률 0.3, 5회, 깊이 4, max_bin 32를 사용했다. `train_model_c`는 MLflow 기록과 저장까지 측정했다. 복원과 예측값 대조는 측정 밖에서 수행했다.
- 서울 공통 v2 판본 1, 30분 T01, 2024.01 학습 → 02 검증이다. 대여소 101~132의 두 기준판 격자를 (60, 127)로 두고 월초부터 10일간 10분 단위로 거래를 생성했다. 0부터 매긴 대여소 순번 s와 월별 시점 i에 대해 대여는 (s+i) % 5, 반납은 (3s+2i) % 7이다. 월별 원본 피처 행은 142,848 / 133,632개다. `month season weekend`를 직접 선택해 필수 입력 포함 8열을 사용했다.
- 같은 입력에서 `tune_model_c`로 새 Study마다 RandomSampler 시드 42와 2개 Trial을 사용했다. 알고리즘 기본 손실 후보와 학습률 0.04~0.15를 탐색하고 반복 수, 깊이, max_bin, 스레드와 시드를 고정했다. Trial 0은 절대오차, Trial 1은 Pseudo-Huber였다. 선택 기준은 구간 타깃별 MAE 평균이다.
- 매번 새 프로세스와 전용 임시 폴더를 사용했다. ABBAABBA 순서에서 첫 A와 B를 예열로 제외하고 각각 3회 중앙값을 냈다. 측정 중 이 작업의 pytest는 실행하지 않았다. 경과 시간은 perf_counter, RSS와 scratch 파일 크기는 약 20ms 간격으로 관측했다. 단계별 시간은 상위 측정에 포함된다.

| 측정 항목 | 최신 develop A | 최적화 B |
|---|---:|---:|
| 학습·검증·저장 전체(초) | 17.644 | 17.710 |
| 월별 결합 합계(초) | 0.240 | 0.225 |
| 검증 전체(초) | 1.393 | 0.901 |
| 예측 캐시 / 수요 집계(초) | 1.303 / 0.056 | 0.855 / 0.035 |
| 타깃당 예측 행 / 유효 표본 | 133,632 / 46,016 | 46,016 / 46,016 |
| 부모 / 하위 프로세스 RSS 피크(MiB) | 387.57 / 219.00 | 376.29 / 218.84 |
| 동시 합산 RSS 피크(MiB) | 582.45 | 582.29 |
| scratch 피크(MiB) | 2.65 | 1.06 |
| Study 전체(초) | 3.772 | 3.560 |
| Trial 0 / 1(초) | 0.916 / 0.828 | 0.885 / 0.635 |
| Study RSS / scratch 피크(MiB) | 390.58 / 0.318 | 382.53 / 0.318 |

**정확성.** 8회 모두 완료했다. 실제 입력 열·데이터 판본·설정, 두 모델의 파일 해시, 유효 키 순으로 정렬한 정답과 복원 예측값의 해시가 일치했다. 구간별·통합 후보와 유효 표본은 각각 46,016건·92,032건이다. 월별·전체 수요 지표의 최대 절대 차이는 반납 MSE 8.89×10⁻¹⁶ 미만이었다. 배치 구성과 합산 순서에 따른 부동소수점 반올림 범위이며 검증 허용오차 10⁻¹⁰ 이내다. 통합 MAE 1.660539, MSE 4.005395, RMSE 2.001348, WAPE 22.140322%, R² 0.359139, Bias −0.000105다. Trial별 설정과 평가 결과는 같았으며 점수는 1.657762 / 7.500065다.

**해석.** 검증 시간은 약 35%, scratch 피크는 약 60% 감소했다. 전체 시간 범위는 17.42~18.78초와 15.22~18.56초, Study는 3.71~3.96초와 3.43~3.81초로 겹친다. 전체 학습 및 탐색 속도 개선은 확정할 수 없다. 합산 RSS 차이도 작다. 프로세스 공유 페이지 중복, 관측 사이의 순간 피크와 외부 부하 영향이 있다. scratch 집계는 모델·MLflow·Study 저장소를 제외했다. 서울 30분은 실측 재고 평가가 없다. 대규모 실행과 120분 재고 평가의 전후 비용은 미측정이다.

#### 서울 60분 재고 포함 추가 비교

같은 [측정 스크립트](../../scripts/benchmark_random_forest.py)(`4811311b`)로 위 A와 B의 학습 코드를 각각 한 번 실행했다. [테스트 입력](../../tests/test_random_forest_memory.py)의 `test_benchmark_round_trip_is_isolated`와 같은 서울 기록 기반 단일 정답 합성 자료를 사용했다. 2024.01 학습 → 02 검증, `features-base` 전체 열, XGBoost 제곱오차, 2회, 시드 42, `nthread=4`, DuckDB 2GB 조건이다.

- 두 실행에서 입력 해시, 설정, 복원 후 수요·재고 지표와 표본 수가 일치했다. 60분 누적 대여는 후보 301건 중 250건, 재고는 후보 50건 중 1건을 채점했다. 재고 MAE는 모델 C 1.7981대, 직전 재고 유지 1대, 과거 평균 5대였다. 월별·시간대별 비교와 개선율도 같았다.
- A → B 순서로 재고 입력 복사를 포함한 학습·검증·저장은 12.44 → 12.10초, 복원·재검증은 0.14 → 0.13초, 부모·자식 동시 합산 RSS의 관측 최대는 572.6 → 569.5 MiB였다. 임시 디스크 피크는 미측정이다. 단일 실행과 재고 관측 한 쌍으로 계산 동등성만 확인했다.

#### 통합 회귀 검증

Python 3.13.18과 `uv sync --locked --python 3.13`으로 준비한 환경에서 학습·평가 229개, 공통 학습셋 76개, 튜닝·워크플로우 등 177개를 검사했다. 28개 파일의 고유 테스트 482개 중 첫 실행에서 476개가 통과했다. 나머지 6개는 Windows의 긴 임시 경로에서 평가·Study 파일을 찾지 못하거나 SQLite 생성에 실패했다. 같은 코드로 짧은 경로에서 다시 실행해 6개 모두 통과했다. 긴 경로 자체의 호환성은 별도 확인이 필요하다.

다음은 로컬 통과 기록에서 대조한 대표 사례다. 파일은 `tests/` 기준이며 모든 알고리즘과 지역·예측 시간의 조합을 전수 실행한 것은 아니다.

| 이슈 #73 확인 항목 | 테스트 파일 | 통과한 테스트 |
|---|---|---|
| LightGBM 설정·저장 기록, Random Forest 복원 | `test_model_c_training.py` | `test_cli_settings_match_boosters_manifest_and_mlflow`, `test_random_forest_shared_bundle_revalidates_and_imports_mlflow` |
| XGBoost·CatBoost 복원과 예측 | `test_model_c_training.py` | `test_xgboost_bundle_preserves_predictions_with_unseen_categories`, `test_catboost_shared_bundle_restores_categories_and_predictions` |
| 30·60·120분별 2·4·6개 모델 | `test_prediction_horizons.py` | `test_prepare_and_fit_only_selected_intervals` |
| 서울·대전 정답 정책, 대전 가중 학습 | `test_target_bundle.py`, `test_daejeon_target_policies.py` | `test_policy_models`, `test_six_weighted_models_round_trip` |
| V3 선택 피처와 재개 조건 | `test_training_feature_selection.py` | `test_cli_records_subset_and_resume_cannot_override_it` |
| Study 재개, 월별 재고 체크포인트 | `test_regional_tuning.py`, `test_model_c_metrics.py` | `test_daejeon_study_resume_requires_same_groups_and_experiment`, `test_resume_real_inventory_and_history` |
| 로컬 전용 학습·평가와 캐시 제한 | `test_model_c_training.py`, `test_queue_staging.py` | `test_elevation_training_and_evaluation_stay_local`, `test_local_only_and_non_queue_inputs_are_not_retained` |
| 통합 워크플로우 검증 재개와 지역별 대기열 | `test_training_workflow.py`, `test_training_platform_v3.py` | `test_prefect_resumes_validation_using_checked_artifacts`, `test_two_regions_share_queue_but_not_models_or_rankings` |
| 리뷰 후 재고 입력 고정과 60·120분 지표 변화 감지 | `test_random_forest_memory.py` | `test_benchmark_round_trip_is_isolated`, `test_benchmark_checks_nested_inventory_scores` |

Windows에서는 각 pytest 실행에 Worktree 안의 짧고 새로 만든 전용 경로를 사용한다. 예를 들어 아래 명령은 기존 자료가 있는 폴더를 재사용하지 않는다. pytest는 지정한 `--basetemp`의 기존 내용을 지울 수 있다.

```powershell
$tmp = "data/t-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
if (Test-Path -LiteralPath $tmp) { throw "이미 사용 중인 임시 경로입니다." }
uv run --no-sync pytest -q --basetemp=$tmp tests/test_training_efficiency.py tests/test_random_forest_memory.py tests/test_target_bundle.py tests/test_unified_workflow.py
```

별도 CLI 검사에서는 서울 30분 `month weekend` 선택으로 T01 v1과 T02 v2의 저장·복원을 확인했다. 두 경우 모두 타깃별 검증 표본 16개와 미산출 R²가 유지됐다. 대전 C는 XGBoost로 필수 입력만 지정해 가중치와 추정 칸 수가 학습 피처에 들어가지 않는지 검사했다.

### 이전 기준의 소규모 전후 비교 (`8b279a97`, 2026-12-22)

Windows, Python 3.13.18, uv.lock, DuckDB 2GB 제한, XGBoost 3.4.1, 단일 스레드, 서울 30분 기록 기반, 시드 42, 제곱오차, 5회, 깊이 4, max_bin 32. 2024.01 학습과 02 검증에 각각 첫 10일, 100곳 × 1,440시점의 14열을 썼다. 0부터 시작하는 행 번호 i에 대해 대여소 번호는 i // 1440, 시점은 i % 1440번째 10분 칸이다. 요일·일중 칸·sin(i × k)의 float32 값 11개(k=1~11)를 추가했다. 3의 배수에만 정답을 두고 대여는 i % 5, 반납은 i % 9로 두되 7의 배수는 반납 결측이다. RandomSampler 시드 42, 학습률 0.04~0.15, Study당 2회다.

다른 pytest가 종료된 뒤 두 버전 모두 이 Worktree 아래 임시 소스 사본에서 실행했다. 각 실행은 새 Python 프로세스를 사용했다. 기준 A와 변경 B를 ABBAABBA 순서로 실행하고 첫 A·B를 예열로 제외했다. 두 사본 모두 Git 메타데이터 조회가 생략된다. 실제 Worktree의 커밋 조회 비용은 별도다. 아래는 각 3회 중앙값이다. 진입 함수는 `train_model_c`와 `tune_model_c`다. 경과 시간은 perf_counter, 메모리는 psutil로 약 20ms마다 읽은 RSS, 디스크는 같은 주기로 확인한 전용 scratch 파일 크기의 합이다. 각 단계는 상위 시간에 포함되며 항목별 중앙값의 합과 전체 중앙값은 다를 수 있다.

| 항목 | 변경 전 | 변경 후 |
|---|---:|---:|
| 일반 학습·검증·저장 전체(초) | 7.716 | 7.605 |
| 검증 사본 / 월별 결합 / 범주표(초) | 0.006 / 0.128 / 0.004 | 0.006 / 0.112 / 0.004 |
| 타깃 워커 합계, 기동·저장 포함(초) | 5.748 | 5.765 |
| 대여 / 반납 워커(초) | 2.904 / 2.844 | 2.841 / 2.924 |
| 검증 전체 / 예측 캐시 / 수요 집계(초) | 0.581 / 0.566 / 0.013 | 0.442 / 0.415 / 0.024 |
| 로컬 모델 폴더 게시(초) | 0.001 | 0.001 |
| 부모 / 자식 / 동시 합산 RSS 피크(MiB) | 401.49 / 227.79 / 570.50 | 372.49 / 226.79 / 569.20 |
| scratch 피크(MiB) | 18.09 | 12.55 |
| Study 전체 / 타깃 4개 학습 합계(초) | 1.049 / 0.765 | 1.045 / 0.744 |
| Trial 0 / 1(초) | 0.446 / 0.423 | 0.435 / 0.408 |
| Study 동시 합산 RSS 피크 / scratch 피크(MiB) | 413.21 / 9.79 | 380.11 / 9.79 |

일반 실행 범위는 7.56~8.31초와 7.04~7.63초, Study는 1.019~1.102초와 1.028~1.056초였다. 일반 실행에서 동시 합산 RSS의 3회 중 최대 관측값은 570.69 / 570.17 MiB였다. 검증과 임시 디스크 비용은 줄었고 전체 학습·Study 시간과 동시 메모리의 차이는 작았다. 다른 Worktree 테스트가 겹쳤던 최초 측정에서는 일반 실행 중앙값이 25.24 → 27.52초였다. 외부 부하와 워커 기동에 민감하다. 공유 페이지 중복, 순간 피크 누락과 OS 캐시 영향이 있다. MLflow·모델 디렉터리는 scratch 합계에서 제외했다. 대규모 실행의 시간과 메모리 절감률은 미측정이다.

**경로별 재확인.** 같은 프로세스에서 같은 복원 모델을 사용해 HEAD와 수정 경로를 교차 실행했다. 경로별 예열 1회 후 4회 중앙값이다. 예측 캐시 생성과 수요 채점은 0.399 → 0.158초, 프로세스 CPU 시간은 0.320 → 0.109초였다. 타깃당 예측 행은 144,000 → 48,000이다. 첫 대여 타깃의 배치 4회 순회와 마지막 초기화는 쿼리 5 → 4회, 0.085 → 0.071초였다. 학습과 전체 Study 시간의 변동은 이 측정에 포함되지 않는다.

- 일반 실행 6건 모두 완료했다. 두 모델의 UBJ 바이트, 유효 키 48,000개에서 복원한 예측값과 정답·결측 위치, 월별·전체 지표·진단과 Trial 설정·검증 결과가 일치했다. pandas 조회 시 대여 정답은 불필요한 NULL 행이 빠져 float64에서 int32로 표시됐다. 예측과 집계는 float64다. 대여 48,000건, 반납 41,142건, MAE 1.208525 / 1.872215건, Trial 점수 1.579357 / 1.565786이다.
- 별도 120분 합성 검사는 401곳 × 하루의 10분 행과 26시간의 정각 재고를 썼다. 정답이 있는 14,436행과 정각 키는 겹치지 않는다. 분할 3개에서 60·120분 각각 9,624건과 전체 보고서가 일치했다. 재고 채점 진입 시 scratch 파일 합계는 51,847 → 31,961바이트였다. 같은 프로세스에서 두 번씩 실행한 재고 단계의 부모 RSS 최대 관측값은 239.5 / 235.0 MiB였다. 이전 실행의 할당자 상태가 남으므로 메모리 부족 해소 여부는 실자료에서 확인한다.

### 실제 학습 PC에서 실행할 순서

[서울 상세 명세](../experiments/reports/seoul-supervised.md#기존-비교의-표본과-재현-조건)와 [대전 진행표](../experiments/reports/daejeon-supervised.md)에 기존 실행 ID부터 대조한다. 각 행에 커밋·잠금 파일, PC·RAM·스토리지·동시 작업, DuckDB 제한, 지역·기간·예측 시간, 월별 dataset_id와 원천 해시, 정답 정책·버전·가중치, 실제 열 순서, 모델·Study ID, 설정 JSON·시드·스레드, 검증 키 해시를 기록한다. 같은 조건으로 완료한 실행은 재사용한다. CPU·디스크 경쟁이 없는 시간에 기준과 후보의 실행 순서를 바꿔 반복하고 편차를 남긴다.

공통 학습셋 v2에서는 두 기간의 품질표와 피처 유효 범위를 확인하고 정책을 선택한 뒤 실제 학습 묶음과 열 순서를 고정한다. 대전 B·C는 같은 정답 파일을 사용하므로 파일 해시와 함께 정책 ID·버전과 가중치도 보존한다. 이전 단일 정답 모델은 생성 당시 기준으로만 재검증한다.

1. **V3 기준 재측정.** 서울은 2025.01~06 학습, 07~12 검증, 120분 C × T01로 시작한다. 기존 1월 → 7월 검사는 입력이 맞으면 생략한다. 저장 설정 복사 시 실제 열·기간을 다시 확인한다. T01 기록과 확인 기준, T02 v2는 각각 분리하고 기존 60분 기록은 같은 조건 재현에만 사용한다. 대전은 2025.04~06 → 07로 예비 검사하고 06까지 확보한 학습 월을 고정한 뒤 07~12로 비교한다. A·B·C를 나눠 같은 실기록 키와 전체 표본을 각각 기록한다. C의 0.5는 학습에만 쓴다.
2. **목적함수.** 먼저 저장 설정 또는 기본 설정으로 네 알고리즘의 실행 가능성을 점검한다. 같은 알고리즘에서 손실과 해당 손실 전용 값만 바꾼다. 대전은 43열 M0와 L1부터 비교한다. MAE·RMSE, 누적 오차와 시간대별 과대·과소 예측을 검토한다. 학습 손실과 Trial 선택 점수, 최종 서비스 선정 기준을 별도로 기록한다.

   | 알고리즘 | 지원하는 손실과 확인할 설정 |
   |---|---|
   | Random Forest | squared_error, absolute_error → criterion. bootstrap 고정, max_samples와 n_jobs 기록 |
   | XGBoost | reg:squarederror, reg:absoluteerror, reg:pseudohubererror(huber_slope), count:poisson(max_delta_step). CPU hist와 max_bin 일치 확인 |
   | LightGBM | regression, regression_l1, huber(alpha), poisson(poisson_max_delta_step). bagging_fraction < 1과 bagging_freq > 0 동시 적용 |
   | CatBoost | RMSE, MAE, Huber:delta, Poisson → loss_function. Ordered는 SymmetricTree에만 적용하고 bootstrap별 subsample과 bagging_temperature를 구분 |

   Poisson은 음수가 없고 각 학습 타깃에 양수 관측이 있을 때 비교한다. 기본 범위는 부스팅 100~1,500회·학습률 0.01~0.2, RF 50~300개여서 Trial별 비용 차이가 크다. XGBoost 기본 학습률 0.3처럼 기본 설정이 탐색 구간 밖인 경우도 있으므로 기준 실행을 남긴다. 탐색 범위와 조건부 필드는 실제 Study의 search_space로 확인한다.

3. **알고리즘.** 4종을 동일 월·피처·정답·평가 키, 같은 스레드 상한과 시간 예산에서 비교한다. 먼저 공통 제곱오차 계열, 이어서 각 알고리즘의 유망 손실을 비교한다. 월별·전체 대여와 반납, 30·60·120분 누적, 출퇴근·큰 오차를 기록한다. 표본 수, 유효 표본 / 후보 키 수, 미완료 월과 사유를 함께 확인한다.
4. **피처.** 같은 월별 판본에서 V3 직접 선택과 기준 대비 실험 그룹을 쓴다. 서울은 C(22열) → D(+T4) → E1~3(각 N-D 이웃) 순서로 한 묶음씩 확인한다. 대전은 M0 → M2~5(최근·SD·OD·DC 각각 추가) → M6(67열)를 비교한다. 전체와 실거래 표본의 순위가 달랐던 L1·M6를 함께 검토한다. 월 기준판·평소 이용량 계산 종료일, 기상 공개 시차, 직전 거래·이웃 수신 시각을 확인한다. 서비스 시점에 늦는 입력은 오프라인 후보로 표시한다.
5. **제한 탐색.** 비용과 오차가 양호한 두 후보에 H01·H02 각 10~15회, 필요할 때 H03 20~30회 추가를 검토한다. 한 후보의 총 시간 상한은 실제 가용 시간에서 최종 재학습·재고 평가 시간을 먼저 뺀 뒤 정한다. 예를 들어 120분 10회와 상위 3개 재학습은 후보당 78번, 30·60분은 각각 26·52번 학습한다. 같은 조건에서 차이가 월별 변동보다 작으면 후보를 유지한다. 축소 실험의 순위는 H04 전체 자료로 재검증한다. 손실과 피처 상호작용은 순위가 뒤집힌 조합만 교차 확인한다.
6. **서비스 선정과 독립 테스트.** 서울은 검증 기간의 Q04 `seoul-q04-dc34e00ab14e94b72dd1`에 적합한 120분 모델로 한정한다. 상위 3개를 일반 학습하고 모델별 확보율과 공통 키의 실측 60분 재고 MAE를 우선 확인한다. 120분 재고와 구간·누적 오차, Persistence·Historical Average 대비 개선, 월별 안정성도 확인한다. 대전은 공통 실기록과 추정 포함 수요를 나눠 평가한다. 대전 정각 재고는 미지원이다. 구간별·누적·통합 MAE·MSE·RMSE와 WAPE·R²·Bias를 함께 기록하고 미산출 사유와 후보·유효 표본 수를 대조한다. 두 지역 모두 복원 후 같은 서비스 배치에 대해 예열 후 30회 추론의 중앙값과 p95, 최초 로딩 시간, 학습·검증 시간, 자원 피크와 완주 여부를 비교한다. 선정 조건과 모델을 고정하고 2026.01~06 중 정제·관측이 갖춰지고 학습·튜닝·선정·시연 조정에 쓰지 않은 월만 한 번 평가한다. 사용 이력이 있으면 이후 미사용 월을 확보한다.

#### Optuna 로컬 진행 상태와 계측

[실행 저장소](../../src/ai_backend/training/tuning_progress.py)는 `local_job` 안에서 지역별 `local_study_database`가 검증한 폴더에 `runtime.sqlite3`를 둔다. 로컬 저장소가 없는 직접 호출은 같은 객체의 메모리 SQLite를 쓴다. `study.sqlite3`의 원자적 초기화와 `writer.lock`을 유지한다. 확정 집계는 작성자 잠금 안에서 읽은 한 번의 `study_summary`에서 가져온다. 로컬 진행 정보는 공유·추천 명세나 모델 가용 시각에 사용하지 않는다.

- `attempts`는 지역·Study 이름, 새 실행 또는 명시적 재개마다 발급한 `execution_id`, 자동 재시도마다 증가하는 `attempt`, 소유 프로세스와 생성 시각, 최신 이벤트와 누적 시간을 보관한다. 준비 중 등록하고 ready에서 영속 `study_uuid`를 결합한다. 최신 활성 행과 키가 일치하고 시도 내 `seq`가 증가할 때만 저장한다. 종료 이벤트와 비활성화는 한 트랜잭션이다. 소유자가 사라졌거나 PID가 재사용됐으면 활성으로 보지 않는다.
- `trial_timings`는 회차·시도·Trial 번호별로 상태, 반복 상한, 단계별·타깃별 초를 기록한다. 별도 제어 행의 읽기와 변경은 `with runtime.transaction() as db` 안에서 `runtime.active(db)`와 같은 연결을 사용한다. 쓰기는 `BEGIN IMMEDIATE`로 직렬화한다. 트랜잭션 중에 학습·추적·다른 DB 호출을 하지 않는다.
- `ready`에서 Study UUID를 결합할 때 SQLite 잠금이 발생하면 트랜잭션을 최대 두 번 더 시도한다. 매번 활성 실행과 시도를 확인한다. 소유권이 바뀌거나 재시도 한도를 넘으면 탐색을 시작하지 않는다. 이후 예상 잔여 시간 계산을 위한 이력 조회는 잠금일 때만 최대 두 번 더 시도한다. 조회에 실패하면 경고를 기록하고 이번 실행의 표본으로 계속한다.
- 명시적 재개가 `ready` 전에 실패하면 같은 지역·이름의 기존 Study UUID를 확인할 수 있을 때만 로컬 시도 요약에 `resume_uuid`를 남긴다. 실행 키는 미결합 상태로 유지한다. 화면은 UUID와 실행 회차·시도를 대조해 최근 재개 실패를 표시한다. 기존 Study의 상태와 점수는 바꾸지 않는다.
- Study 요약 조회나 완료 알림이 실패해도 Optuna가 이미 확정한 Trial 상태를 계측에 사용한다. 요약 오류는 호출자에게 전달하며 진행 집계는 마지막으로 읽은 값을 유지한다. 계측 저장 중 파일이나 DB 입출력이 실패하면 확정·종료 기록만 같은 순번으로 한 번 더 시도한다. 두 번 모두 실패한 확정 Trial은 실행 중 메모리에 보관한다. 다음 저장이나 종료 시 오래된 순번부터 다시 전송하고 SQLite 또는 임시 파일에 저장된 항목만 제거한다. 종료까지 두 저장 경로가 모두 막혀 있으면 해당 계측값은 남지 않을 수 있다.
- SQLite 잠금으로 Trial 확정이나 종료를 바로 저장하지 못하면 같은 로컬 폴더의 `runtime-pending/`에 해당 이벤트와 계측값을 파일별로 보관한다. 읽기 가능한 동안에는 `active`, `read`, `timings`가 이 기록까지 반영한다. 다음 쓰기 트랜잭션에서 최신 활성 행과 실행 키가 일치하고 순번이 증가하는 기록만 차례로 반영한다. 커밋 후 임시 기록을 정리하며 롤백하면 다음 쓰기에서 재시도한다. JSON이나 필수 필드가 손상된 파일은 조회에서 제외하고 다음 쓰기 커밋 후 같은 폴더에 `.invalid` 확장자로 격리한다. 격리된 Trial의 소요 시간은 복구되지 않을 수 있다. 이 폴더는 공유하거나 Study 재개 조건에 포함하지 않는다.
- 화면은 `read_snapshot(study_uuid)`로 최신 이벤트와 해당 Study의 시간을 한 읽기 트랜잭션에서 조회한다. 임시 기록도 한 번만 읽는다. 등록 후 첫 이벤트가 없는 동안에는 같은 조회에서 실행 프로세스가 살아 있고 Study UUID가 미지정이거나 일치할 때만 시간 정보에 `preparing_attempt`를 포함한다. 실시간 알림은 같은 실행·시도의 더 높은 순번만 화면에 반영한다. 새 시도는 통합 조회에서 확인한 뒤 표시한다.
- 타이머와 수동 새로고침이 겹치면 가장 최근 요청만 화면에 반영한다. 재시도 전이는 조회 도중 갱신되는 객체와 분리해 마지막으로 화면에 반영한 이벤트와 비교한다. 같은 대시보드의 실행 정보가 없는 경우에는 저장된 실패 시각과 Prefect의 재시도 설정으로 남은 확인 시간을 계산하고 단조 시계로 만료를 판정한다. 조회 오류는 정상적으로 읽은 빈 결과와 구분한다.
- [계측기](../../src/ai_backend/training/tuning_observer.py)의 선택형 `on_progress(event)`는 v1 실행 키, 현재 Trial과 순번·타깃·반복·검증 월, 확정 수와 상태, 경과·UTC 시각·예상 범위와 자원 표본을 전달한다. 일반 알림은 초당 최대 1회, 저장은 5초 간격이다. 단계·검증 월 전환, 결과 확정과 종료는 바로 저장한다. 타깃 마지막 반복은 알림만 추가할 수 있다. 경합으로 진행 저장이 지연돼도 후보의 점수 판정은 유지한다.
- 단조 시계로 입력 준비(`prepare`, 120분 경계 산출 포함), 타깃 입력(`matrix`, 메모리맵 진입부터 yield 직전까지 또는 XGBoost 행렬·CatBoost 파일 준비), 학습(`fit`, LightGBM Dataset 지연 구성 및 CatBoost 워커 포함), 중간 검증(`monitor`, 호출 시에만), 전체 검증(`validate`), 결과 속성 저장부터 FrozenTrial 콜백 진입까지(`record`)를 구분한다. MLflow 시작·Trial 기록·동기화는 별도로 잰다. 전체 경과에는 계측·후보 추출·정리 등도 들어가므로 단계 합계와 다를 수 있다.
- 자원 값은 부모와 하위 프로세스 RSS 합의 관측 최댓값과 임시 볼륨 여유 공간의 관측 최솟값이다. 공유 페이지의 중복, 표본 사이의 순간 최대치, 다른 작업의 디스크 변화에 유의한다. [검증](../../tests/test_tuning_progress.py)과 [화면 사용법](guide.md#optuna로-모델-c-공통-설정-탐색)을 참고한다.

#### Optuna 예산과 Pruning 결정

Study는 전체 구간·방향의 타깃별 선택 지표(MAE·MSE·RMSE 중 하나)를 같은 비중으로 평균한다. [상태 분류](../../src/ai_backend/training/tuning_storage.py)는 `interrupted_trial_numbers`와 Trial의 `interrupted` 표식을 우선한다. COMPLETE·FAIL·PRUNED만 소비하고 INTERRUPTED·RUNNING·WAITING은 제외한다. 같은 총 목표로 재개하면 소비한 수를 뺀 잔여만 실행한다. Study 요약과 MLflow의 최적 후보 선정, [공유본 검증](../../src/ai_backend/training/study_sharing.py)은 같은 기준으로 순위를 계산한다. COMPLETE 중 학습 설정이 있고 예측 구간과 선택 지표가 일치하며 전체 타깃의 검증 점수를 다시 계산한 값이 Optuna 저장값과 같은 후보만 포함한다. 검증 기록에 선택 지표가 없는 구형 Trial은 Study의 지표를 따른다. 지표가 달라 순위에서 제외된 Trial도 공유 이력과 체크섬에 포함하고, 모든 완료 Trial의 설정·예측 구간·타깃별 점수·저장 점수를 검증한다. 시간 제한은 해당 호출의 새 Trial 시작을 제한한다. 진행 중인 한 건의 종료까지 여유를 둔다. 알고리즘 내부 스레드와 DuckDB, 임시 파일, 워커 메모리가 겹치므로 n_jobs=1을 유지한다.

[일반 튜닝 제어](../../src/ai_backend/training/tuning_control.py)는 로컬 Study 폴더의 `runtime.sqlite3`에 진행 이벤트와 별도인 `stop_requests`를 둔다. 실행 등록 직후 일반 튜닝만 제어를 열고 준비 완료 시 UUID를 결합한다. 지역·Study 이름·실행 ID별 첫 요청과 승인 시각, 각 시도 번호와 마지막 확정 Trial 번호를 보존한다. 자동 재시도는 시도 번호만 올리고 명시적 재개는 새 실행 ID를 쓴다. 실행 키와 소유자가 현재 유효한지 확인하고, 요청과 후보 시작 승인을 같은 쓰기 트랜잭션으로 직렬화한다. Optuna 결과 확정과 Trial 추적 뒤 다음 시작을 판정하고, 최종 추적 동기화 뒤 접수 마감과 마지막 승인을 함께 확정한 다음 실행을 비활성화한다. 이 상태는 공유 명세와 학습 조건에 넣지 않는다.

기존 DB에서는 쓰기 트랜잭션 안에서 열을 확인하고 누락된 `immediate_at REAL`만 추가한다. 최초 요청은 `requested_at`에 유지하고 즉시 중지를 선택한 시각을 `immediate_at`에 한 번 기록한다. 해당 열이 없거나 값이 NULL이면 기존 완료 후 중지 방식이다. 승인 전까지만 즉시 중지로 전환할 수 있다. 저장 응답이 끊기면 동일 키와 요청 모드까지 대조한다.

[학습 경로](../../src/ai_backend/training/tune_model_c.py)는 입력·타깃·월 경계에서 즉시 확인하고, 행렬 배치와 반복 콜백에서는 단조 시계로 0.5초마다 조회한다. 검증을 마치고 Optuna에 결과를 넘기기 직전 쓰기 트랜잭션을 통해 저장 여부를 결정한다. 그 이전에 접수한 즉시 중지는 `TuningStopRequested`로 전달한다. Optuna는 예외를 처리해 FAIL로 확정하고 완료 콜백을 호출한다. `interrupted=True`를 우선해 논리 상태는 INTERRUPTED, MLflow 자식은 KILLED로 기록한다. 저장 승인 후 들어온 요청은 결과를 보존하고 다음 후보와 자동 후속 작업을 막는다. 검증은 [즉시 중지 테스트](../../tests/test_tuning_immediate.py)와 [화면 테스트](../../tests/test_tuning_stop_ui.py)를 사용한다.

요청 저장 결과가 불분명하면 클릭 당시 실행 키로 다시 읽어 접수 여부를 확인한다. UUID 결합과 Trial 경계 판정에서 SQLite 잠금이 발생하면 기존 트랜잭션을 벗어나 한 번 더 시도한다. 확인할 수 없는 상태에서는 다음 Trial을 시작하지 않는다. 입력 준비나 기록이 실패하면 최초 오류를 유지하고, 중지 제어 처리 중 추가로 발생한 오류를 함께 남긴다.

정상 정지 시 잔여가 있으면 PARTIAL, 소진하면 유효 순위 유무에 따라 COMPLETE 또는 FAILED다. 실행별 `stop_acknowledged`가 있으면 COMPLETE여도 자동 후속 작업을 시작하지 않는다. 입력·저장 실패는 별도 오류로 전파한다. 통합 워크플로우는 기존 작업별 정지 요청과 경계 검사를 사용한다.

[공통 설정](../../src/ai_backend/training/tuning_options.py)은 새 Study와 워크플로우의 `request.tuning_options`에 판본 2, `preset`, `tpe_startup_trials`, `early_stopping`, `monitor`, `pruning`을 저장한다. 기본값과 빠른 프리셋에서 `pruning`은 null이다. 활성 설정은 `{"method":"same_step_median","version":1,"min_references":3}`이며 최소 비교 수는 3 이상의 정수이고 TPE 초기 후보 수와 독립적이다. LightGBM의 `early_stopping` 객체는 `min_rounds`, `patience`, `min_delta`를 담고 `monitor`는 v1·행 상한·Study 선정 지표를 고정한다. 두 기능 중 하나라도 켜면 표본을 한 번 준비한다. 둘 다 끄면 표본과 반복 기록을 추가하지 않는다. Study의 `n_trials`, `sampler`, `seed`, `timeout_seconds`, `selection_metric`, `search_space`는 기존 위치에 둔다. 실제 범위와 [실행 방법](guide.md#optuna로-모델-c-공통-설정-탐색)을 확인한다.

재개할 때 지역·프로필·학습과 검증 월·데이터 판본·피처와 열 순서·정답 정책과 가중치·예측 시간·평가 방식·탐색 공간·Sampler·옵션을 대조한다. 기존 목표 증액과 명시한 시간 제한 변경을 허용하며 로컬 전용 제한은 유지한다. 새 실행의 시드는 중단 시도까지 포함해 `(seed + 전체 Trial 기록 수) % 2**32`다. 연속 실행과 후보 순서가 달라질 수 있다. 원본 `code_version`과 다르면 재개를 거절한다. 별도 허용한 커밋 조합은 없다. Git 변경이 있거나 커밋을 확인할 수 없으면 패키지의 Python·TOML 파일과 소스 트리에 있는 `pyproject.toml`·`uv.lock`의 상대 경로와 내용으로 `code_version.source_sha256`을 계산한다. 기존 Trial이 있으면 같은 Git 상태와 같은 체크섬을 요구한다. 변경되었거나 불명인 구형 판본에 체크섬이 없으면 새 Study로 시작한다. 최근 재개 판본은 로컬 `resume_code_version`에 기록한다. 실행 회차와 재시도 번호, 진행·중지 상태, Prefect·MLflow 실행 ID는 설정 비교와 공유 체크섬에 포함하지 않는다. Sampler 시드의 이력 수와 남은 Trial을 구할 때 쓰는 예산 소비 수는 구분한다.

[공유 형식](../../src/ai_backend/training/study_sharing.py)의 `format_version`과 튜닝 설정 판본은 별개다. 설정 필드가 없는 Study는 v1으로 해석하고 기존 공유 형식 1과 추천 출처를 유지한다. 기존 Trial에 누락된 정답 경계나 옵션을 추가하지 않는다. 새 공유 형식 2는 정규화된 설정을 포함하고 로컬 실행·제어 정보와 자유 형식 오류는 내보내지 않는다. 탐색 공간이 있는 Study는 공유·조회와 추천 출처 생성 시 완료된 Trial의 파라미터를 다시 적용한다. 다른 파라미터에 따라 좁아진 실제 수치 범위를 검사하고, 조건부 후보와 고정값을 포함한 학습 설정이 기록과 일치하는지 확인한다. 추천 학습 JSON에는 탐색 옵션을 추가하지 않는다.

활성 Study의 `monitor_metadata`에는 [표본 규칙과 타깃별 건수·체크섬](../models/supervised.md#lightgbm-탐색용-검증-표본과-조기-종료)을 저장한다. 조기 종료를 켠 COMPLETE만 추천·공유 시 전체 타깃의 `executed_rounds_by_target`과 `best_rounds_by_target`을 검증한다. Pruning 단독 실행은 반복 맵을 만들지 않는다. 중단된 Trial의 부분 기록은 공유하지 않는다. 표본 생성, Python 채점, Pruning의 모델 예측과 중간 보고·판정은 monitor에 집계한다. Trial의 `pruning_decision_seconds`는 monitor에 포함된 보고·판정 시간이다. 조기 종료용 LightGBM 내부 예측은 fit에 집계한다. MLflow 부모의 `study_config.json`과 완료 자식의 `settings.json`에서 설정과 반복 기록을 확인한다.

동일 실행에서 중지 승인 후 MLflow 동기화만 재시도할 때는 저장된 Study UUID와 입력 조건을 대조하고, 월별 입력 준비·표본 생성·추가 학습을 건너뛴다. 사용자가 별도 실행으로 재개할 때는 월별 입력과 표본을 다시 확인한다.

워크플로우는 공유 전에 tune 단계에 선택한 Trial·출처·최적 반복 수를 고정한다. 모델 명세에 최적 반복 수를 넣은 뒤 복구 식별값을 계산한다. 게시 재시도는 이 설정과 저장된 명세·체크섬이 일치할 때 같은 모델과 Run으로 계속한다. 조기 종료를 사용하지 않은 기존 기록에는 이 값을 추가하지 않는다.

**[쌍별 Pruning](../../src/ai_backend/training/tuning_pruning.py)**은 새 LightGBM Study에서만 명시적으로 선택한다. 인메모리·SQLite 생성과 재개 시 저장된 규칙으로 Pruner를 구성한다. Early Stopping은 타깃 하나의 반복을 줄이고, Pruning은 현재 Trial의 남은 타깃 학습을 생략한다.

- `make_pruner(None)`은 비활성 경로다. 활성 경로에서는 Trial마다 `TrialPruning`을 새로 만들고 `PredictionHorizon.targets` 순서로 `on_model`에 모델을 전달한다. 공용 검증 표본에서 타깃을 한 번씩 채점한다. 대여·반납 k쌍을 마치면 공용 `monitor.average`로 앞 2k개 점수를 같은 비중으로 평균해 `trial.report(value, step=k)`로 기록한다. 30·60·120분의 마지막 단계는 각각 1·2·3이며 보고만 한다. 정상 반환 후 `finish()`로 누락을 검사하고 기존 전체 검증으로 순위를 정한다.
- Trial의 `pruning_context`에는 방식·판본·최소 비교 수·지표·예측 시간·타깃 순서와 두 식별값을 남긴다. `sample_id`는 모든 타깃의 digest·월별 건수 등 `monitor.metadata()` 전체, `study_context_id`는 Study UUID·지역·기간·데이터 판본·피처·정답 정책·경계·평가 및 탐색 조건의 해시다. 객체 키만 정렬하고 배열 순서는 유지한다. 예산과 실행 상태는 제외한다. 기존 Trial에 식별값을 소급하지 않는다.
- 같은 Study에서 번호가 앞서고 위 조건이 같은 유효한 전체 검증 완료 후보만 비교한다. 후속 타깃이 있을 때만 `trial.should_prune()`을 호출한다. 기본 규칙은 해당 단계의 유한한 0 이상 오차가 3개 이상이고 현재 오차가 중앙값을 초과하면 탈락시키는 것이다. 동률은 유지한다. `pruning_steps`에는 판단한 단계별 점수·비교 수·중앙값·사유와 완료·생략 타깃 수를 저장한다. 즉시 중지는 채점 전후에 확인한다. 탈락 직전 `check_stop(final=True)`가 승인되면 근거를 저장하고 `TrialPruned`를 전파한다. 이후 접수한 중지 요청은 확정 결과를 유지하고 다음 후보를 막는다.
- [판정과 SQLite 재개](../../tests/test_tuning_pruning.py), [중지·계측·예산](../../tests/test_tuning_pruning_state.py), [합성 점수 순차 재생](../../tests/test_tuning_pruning_replay.py)은 고정 표본과 모델 대역을 사용한다. [실제 LightGBM 통합 테스트](../../tests/test_tuning_pruning_integration.py)와 [고정 후보 실험](../experiments/reports/seoul-supervised.md#쌍별-pruning과-트리-진행률-재생)에서 완주 대조군과 누락 위험을 확인한다.
- 재개와 공유 시 이전 유효 COMPLETE만 순서대로 다시 모아 단계와 근거를 검증한다. 로컬 재개 시 Optuna 보고값도 대조한다. PRUNED는 한 후보의 예산을 소비하고 전체 검증·추천·최종 학습·완주 시간 추정에서 제외한다. Optuna가 보존한 중간값은 최종 점수가 아니다. 중지로 인한 INTERRUPTED와 PRUNED의 MLflow 상태는 모두 KILLED이며 각각 `moduta.interrupted`와 `moduta.pruning_reason`으로 구분한다.

## 공통 학습셋 통합 검사

### 서울·대전 학습 화면 예시

아래는 임시 Drive의 60분 합성 자료로 `tests/test_unified_ui.py`의 정책 전환 사례를 연 화면이다. **월** 묶음은 두 지역 모두 전 행에 값이 있다. 정답 수는 기간 경계를 적용하기 전의 0~30분 대여 타깃으로, `quality.json`의 `target_files`에서 추정 정답 파일을 기준으로 읽었다.

| 지역과 정책 | 학습 월 → 검증 월 | 월 피처 유효 행 수 (학습 / 검증) | 유효 정답 수 (학습 / 검증) |
| --- | --- | ---: | ---: |
| 서울 T02 | 2024-01 → 2024-02 | 8,784 / 8,352 | 10 / 16 |
| 대전 C | 2025-06 → 2025-07 | 8,640 / 8,928 | 291 / 291 |

| 서울에서 추정 0건 포함 선택 | 대전에서 정책 C 선택 |
| --- | --- |
| [![서울 T02와 기간별 피처 보유율](../images/unified-seoul.png)](../images/unified-seoul.png) | [![대전 C와 기간별 피처 보유율](../images/unified-daejeon.png)](../images/unified-daejeon.png) |

#### 재배치 예측기와 서울 API 검수

`tests/test_unified_inference.py`에서 120분 모델을 사용한다. 서울 T01·T02는 검증 이후 월의 피처와 명세만으로 30·60·120분 예측과 판본을 확인한다. 대전 C는 검증 월의 피처로 내부 ID 연결과 월 교체 실패 후 복구를 확인한다. 이 사례로 독립 평가 점수를 산출하지 않는다. 공통 v2는 `ModelCSource`에서 피처 사본의 해시, 모델의 선택 열, 스키마와 실제 열 순서·자료형을 확인한다.

### 변경 지점과 통합 확인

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

## 구조 개편의 남은 확인 사항

두 지역에서 같은 원본 유형을 검색하고 동일한 월별 생성·학습·평가 흐름을 실행할 수 있는지 확인합니다. 이전 도구를 적용할 때는 두 지역의 경로, 카탈로그, 실행 이력과 복원 결과를 대조합니다. 실제 Drive 이동은 별도 작업입니다. 진행 중인 항목은 담당 이슈와 연결하고 완료된 체크리스트는 다시 작성하지 않습니다.

| 전환 전 확인 | 증거 |
|---|---|
| 폴더·카탈로그 | 두 지역의 동일 월로 이전·신규 경로의 중복과 누락을 대조 |
| 자료 이전 도구 | 임시 폴더에서 중단·재개·원복 결과와 체크섬 기록 |
| 학습·검증·튜닝 | 같은 키의 입력·정답, 사용 피처와 지역 필터 대조 |
| 로컬·원격 실행 | 지원 범위별 Worker 결과와 구버전 모델 조회 확인 |
| 실제 전환 | 팀 승인 후 이전 목록, 복원 위치, 담당자와 검증 결과 기록 |

[초기 구조 전환 항목과 완료 기준](https://github.com/MoDuTa/ai-backend/blob/95a8ebaa1826fcb0ed7ca6f63505b0f404858310/V3_TASKS.md) · [V2·V3 화면 검수 기록](https://github.com/MoDuTa/ai-backend/blob/95a8ebaa1826fcb0ed7ca6f63505b0f404858310/Design.md)

## 공유와 입력 자료 제한

#### 팀 공유 범위와 확장 방향

공유 경로를 추가할 때 [저장소 전환 기준](#drive-폴더와-저장-규칙)을 확인합니다. 지역별 저장 위치는 `core.paths.RegionPaths`, 기존 등록 키의 파일 조회는 `storage.inputs.input_path`, 상대 경로와 연결 폴더 검사는 `storage.filesystem.FileStore`를 사용합니다. 공유 루트에는 항상 `bike-ai`를 넘깁니다. 폴더를 실제로 이동하거나 정제본의 원본 해시를 다시 쓰지 않고 임시 Drive에서 두 구조를 검증합니다. 경로 변경 시 `tests/test_storage_layout.py`와 `tests/test_dataset_sharing.py`를 함께 실행합니다.

| 위치 | 관리할 내용 |
| --- | --- |
| GitHub | 공통 Python 코드, 기본 등록 설정, 화면, 테스트, 문서. 새로운 계산·결합 방식은 이를 지원하는 코드도 함께 배포합니다. |
| 공유 Drive의 `bike-ai/` | 공유 가능한 원본·정제 표, 지역별 사용자 피처 정의, 월별 학습셋, 모델과 실험 결과. 팀원 PC마다 다른 절대 경로는 공유 설정에 넣지 않습니다. |
| 프로젝트의 로컬 `data/` 및 `.env` | 작업 파일, MLflow 추적 DB, 실행 중인 Optuna Study, 로컬 전용 데이터와 산출물은 `data/`에 둡니다. 실행자 설정과 인증 정보는 `.env`에서 읽습니다. |

**목록과 학습 연결을 따로 확인합니다.** 자료가 한글 이름으로 묶여도 월별 입력 판정과 피처 생성 코드가 지원해야 학습에 쓸 수 있습니다. 현재 브랜치에 `features/drive_catalog.py`가 있으면 `regions/<지역>/config/catalog.json`의 목록·그룹과 로컬 등록 정보를 함께 확인합니다. 사용자 피처의 실행 정의는 `regions/<지역>/config/custom_features/`에서 읽습니다.

**공유 설정 확장 목표**는 한 PC에서 정리한 파일 묶음과 피처를 다른 PC에서도 새로고침으로 사용하는 것입니다. 결합 키, 공개 시차, 유효 기간을 설정으로 확장할 때는 지원하는 방식만 허용하고, 생성 당시 적용한 정의와 버전을 학습셋에 남깁니다. 예를 들어 공개 시차가 60분에서 120분으로 바뀌면 같은 이름의 이전 학습셋과 구분해야 합니다. 화면 표시만 바꾼 경우와 계산 결과가 바뀌는 경우를 나눠 검증합니다.

**지역별 화면 연결**은 `ui/dashboard.py`의 `update_policy_tabs`에서 관리합니다. 지도는 `ui/regional_map.py`의 `MAPS`, 강화학습과 검증은 `rebalancing/regions.py`에서 지원 지역을 확인합니다. 두 지역 모두 운행 재생과 정책 검증을 지원합니다. 대전은 `simulation/daejeon.py`에서 전월 기준판과 건별 ZIP을 읽습니다. `rebalancing/adapters/daejeon.py`의 `audit_day`로 10분 실적을 대조하고, 공통 엔진에 넘길 때는 자정 상태와 반납 규칙을 명시합니다. 타슈 입력 변경 시 `tests/test_tashu_replay.py`를 실행합니다.

**대전 정책 E**는 `load_experiment_day`에서 대여소별 모의 재고 5대·거치대 10개를 지정합니다. 모의 센터 1곳, 같은 예측기(과거 평균 B v2 또는 대전 120분 모델 C), 10분 규칙 배차를 공통으로 두고 B·C·E를 비교합니다. 이는 기존 연결 검증입니다. [⑭ 대전 설계](../experiments/plan.md#대전-타슈-예측기와-정책의-기간-분리)의 본 비교는 C·E입니다. 운영 목표 F는 대전 모델·근무표·API로 별도 검증하며 서울의 가중치와 실측 재고 판정을 이식하지 않습니다. 초기 조건·예측 방식 변경 시 입력·예측기 버전을 갱신하고 `tests/rebalancing/test_regional_rl.py`, `tests/test_regional_dashboard.py`, `tests/test_regional_replay.py`로 두 지역의 정책 선택과 기록 분리를 검증합니다.

두 지역의 정책 학습·검증에는 `rebalancing/experiment_settings.py`의 동일한 운영 조건과 보상 정의를 사용합니다. 모델 C는 당일 시민 반응과 무관한 피처로 한정하고 모델을 선정한 마지막 달 이후에 정책을 학습합니다. 예측기와 저장 형식을 바꾸면 `uv run --locked --group rl pytest -q tests/test_rl_model_bridge.py tests/test_regional_replay.py tests/rebalancing`으로 6개 회귀 모델 연결, 정책 재개, 하루 진단과 과거 기록 호환을 확인합니다.

**운행 재생**을 연결할 때는 `simulation/replay.py`의 `ReplaySource`에 해당 지역의 대여소 기준판과 하루 운행 조회 함수를 함께 등록합니다. 대여소 인덱스와 운행 출발·도착 ID의 자료형을 맞추고, 캐시는 공통 코드가 분리한 경로를 사용합니다. 기존 기간 비교 규칙과 실측 재고를 검증한 경우에만 `observations`를 연결합니다. 모델·검증 기록·비교 이력을 조회할 때 지역 ID를 명시하고, 미등록 지역에 서울 자료를 대신 표시하지 않습니다. 변경 후 `tests/test_regional_replay.py`, `tests/test_regional_dashboard.py`와 `tests/test_simulation_workspace.py`에서 지역별 재생·전환·재접속을 확인합니다.

**S3 이전**은 향후 검토 항목입니다. 저장소를 확장할 때는 상대 경로와 데이터 버전 규칙을 유지하고 파일 조회·게시를 계산 코드와 분리합니다.

#### 고도 자료의 출처와 공유 범위

팀 공용 대여소 고도에는 [NASA SRTMGL1 V003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003)을 사용합니다. **NASA SRTM 원본 ZIP과 정제한 대여소별 고도는 팀 Google Drive에 저장할 수 있습니다.** 다른 입력에도 공유 제한이 없으면 이 피처를 포함한 학습셋·모델·튜닝·평가 결과도 공유할 수 있습니다. 팀원 PC에 국내 DEM 파일을 따로 준비할 필요가 없습니다.

- **출처 확인** — 원본과 정제본의 `manifest.json`에서 제품 ID `SRTMGL1.003`, 원본 타일과 대여소 기준판의 SHA-256을 확인합니다. 파일명이나 `elevation`이라는 단어만으로 공유 여부를 결정하지 않습니다. 출처가 불분명하면 게시 전에 원본을 확인합니다.
- **서울 학습 입력** — 등록 ID는 원본 `seoul_srtm_raw`, 정제본 `station_srtm`입니다. 선택 피처 `srtm_elevation`은 정제본의 `elevation_m`을 학습 열 `srtm_elevation_m`으로 연결합니다. 기준월·대여소 번호·적용 시작일이 일치하고 `elevation_status`가 `ok`인 값만 사용합니다. 결측은 `NULL`로 유지합니다.
- **기존 국내 DEM** — 국토지리정보원 DEM 원본과 파생값, 이를 사용한 기존 산출물은 계속 로컬 전용입니다. 팀 목록에는 이름과 설명만 공유합니다. NASA 자료와 섞인 경우에도 국내 DEM의 제한을 유지합니다. 공유용 결과가 필요하면 NASA 원본에서 다시 생성합니다.
- **게시 검증** — 원본이나 임시 사본에 적용된 `local_only`는 재시도·수동 게시에도 유지합니다. 공유 코드를 변경할 때는 임시 Drive에서 NASA 단독 자료의 게시·재조회와 국내 DEM 포함 자료의 게시 차단을 각각 검사합니다.

## 지역별 피처 확인

### 학습셋 조합과 버전

월별 생성과 Prefect에서는 `feature_profile`로 조합명을 계산합니다. 서울 기상·기압 보완 정책의 버전은 `features/profile_versions.py`에서 관리합니다. 계산이 바뀌면 해당 버전을 올리고 기존 경로는 보존합니다. 조합명이 축약될 수 있으므로 이름을 직접 분해하지 말고 `profile_groups`와 월별 명세를 사용합니다.

### 정제와 학습셋 생성

1. [전처리 모듈](../../src/ai_backend/preprocessing)의 입출력 형식과 [정제 명령](guide.md#데이터-정제-스크립트)을 확인합니다. 형식이 달라졌으면 샘플에서 컬럼명, 인코딩, 날짜, 대여소 키를 먼저 검증합니다. Drive에서 큰 ZIP을 직접 읽기 어렵다면 해당 파일을 로컬로 복사해 처리할 수 있습니다.
2. 파일의 기간, 키 중복, 행 수와 NULL을 확인하고 검증한 정제 결과를 `processed/`에 보관합니다. 기존 파일을 다시 계산할 때는 입력 범위와 교체 대상을 기록합니다. 전년 12월 대여분의 다음 해 1월 반납은 `rental_10min --january`로 반영합니다.
3. **데이터 목록·생성** 탭에서 월과 피처 조합을 선택합니다. 필수 입력은 대여소 기준판과 월별 10분 집계입니다. 입력 조회는 [`dataset_catalog.py`](../../src/ai_backend/features/dataset_catalog.py), 월별 입력 판정은 [`monthly_inputs.py`](../../src/ai_backend/features/monthly_inputs.py), 피처 생성은 [`build_monthly_dataset.py`](../../src/ai_backend/features/build_monthly_dataset.py), 정답 생성은 [`build_targets.py`](../../src/ai_backend/training/build_targets.py)를 확인합니다.
4. 기존 등록 패턴에 속하지 않는 새 원본·정제 파일은 **보유 데이터**에 미등록으로 표시됩니다. 지역별 CSV·Parquet 표는 [사용자 피처 만들기](#미등록-파일에서-사용자-피처-만들기)에서 파일, 결합 키, 실제 사용 가능 시각, 수치 열을 지정합니다. 정의는 공유 Drive의 `regions/<지역>/config/custom_features/`에 묶음별 JSON으로 저장합니다. 현재 서울 파이프라인은 서울 정의를 사용합니다. 공통 전처리가 필요한 기본 데이터는 [데이터 등록 파일](../../src/ai_backend/config/datasets.toml)과 해당 처리 모듈을 사용합니다.

- 월별 출력은 `data/training_sets/features-<조합>/YYYY-MM/`의 `features.parquet`, `targets.parquet`, `manifest.json`, `quality.json`입니다. 대시보드와 Prefect에서 생성·확인한 월 중 공유 가능한 결과만 `bike-ai/training_sets/features-<조합>/YYYY-MM/`에 게시합니다. 기존 로컬 결과는 데이터 상세에서 **Drive에 공유**를 누릅니다. 같은 월·조합에 다른 공유본이 있으면 기존 결과를 보존합니다. 팀원은 **학습** 탭에서 공유 Drive 학습셋을 선택할 수 있습니다.
- 서울·대전 월별 정답은 [PredictionHorizon](../../src/ai_backend/training/prediction_horizons.py)으로 구간을 정합니다. 생성 CLI에서 `--max-minutes 120`을 지정하면 0~30·30~60·60~120분의 대여·반납 6개 열을 만들며, 각 구간은 독립적으로 관측 여부를 확인합니다. 60분 외의 결과는 `horizon-30m/ 또는 horizon-120m-v2/` 아래에 보관합니다. 대전은 같은 분할의 실적만 사용합니다. 기존 60분 학습·평가 및 자동 공유 경로와 섞지 않습니다. [구간별 생성 테스트](../../tests/test_target_horizons.py)를 함께 확인합니다.
- 기존 60분 학습셋의 피처를 그대로 사용할 때는 [정답 확장 CLI](../../src/ai_backend/features/upgrade_targets.py)를 사용합니다. 원본의 정답 기준과 로컬 전용 판정을 유지하고, 이전 구간의 값이나 입력 판본이 달라지면 중단합니다. 새 판본의 `target_upgrade.parent_dataset_id`와 피처 SHA-256을 원본과 대조합니다. [정답 확장 테스트](../../tests/test_upgrade_targets.py)를 참고하세요.
- [기간 경계 처리](../../src/ai_backend/training/model_c_data.py)는 학습·검증·테스트별로 연속 선택한 월의 끝을 사용합니다. 각 정답의 종료 시각이 그 경계보다 늦을 때만 임시 결합 파일에서 해당 정답을 `NULL`로 바꿉니다. 경계가 바뀌면 [표본 수와 결측 테스트](../../tests/test_prediction_horizons.py), 이용량 평가 버전과 중단된 학습의 복구 키도 함께 점검합니다.
- 피처와 정답은 `station_no`와 `prediction_at_kst`로 결합합니다. 시간은 KST이고 10분 구간은 시작 시각을 포함하고 종료 시각을 제외합니다. 수집이 확인된 0건과 관측이 없는 구간의 `NULL`을 구분합니다.
- 학습 피처에는 예측 시각까지 이용 가능했던 값을 씁니다. 날씨 실황은 현재 1시간 시차를 두고, 교통은 선택 월 시작 직전 56일의 같은 요일·시간대 평균을 사용합니다. 행사 피처는 보관된 일정을 사용하므로, 당시 공개 시점을 확인할 수 없다는 제약을 검증 결과에 남깁니다.
- S-DoT는 대상 월 전에 공개된 센서 위치 기준판과 이전 관측으로 월별 프로필을 만듭니다. 주간 공개 시차 가정, 센서 반경, 사용한 원본을 정제 manifest에 남깁니다. 명령과 입력 규칙은 [S-DoT 정제 안내](../data/seoul.md#s-dot-유동인구-피처)을 참고합니다.

서울 월별 피처·정답의 대량 쿼리는 [대여소 배치 처리](../../src/ai_backend/features/station_batches.py)를 사용합니다. 대여소 정렬과 범위 필터는 같은 문자열 키를 사용하고, 월 경계 정답을 계산할 때는 다음 달의 필요한 10분 실적까지 유지합니다. 이웃 피처는 예측할 대여소만 범위로 나누고 참조할 이웃을 같은 범위로 잘라내지 않습니다. 새 결합은 배치 크기를 바꿔도 모든 열과 결측 위치가 같은지 검사합니다. [메모리 측정 스크립트](../../scripts/benchmark_monthly_dataset.py)의 결과는 로컬에만 둡니다.

## 추가 화면 검수

### 같은 탭으로 돌아왔을 때

| 상황 | 화면 동작 |
| --- | --- |
| 최소화·탭 이동 후 복귀, 일시적인 단절 | 같은 클라이언트가 재연결되면 현재 메뉴와 편집값을 그대로 사용한다. 목록을 갱신하려면 **목록 새로고침**을 누른다. |
| 같은 탭에서 전체 페이지 새로고침 | 메뉴, 지역, Drive, 최대 예측 시간, 생성 월, 학습셋 위치와 피처 조합, 학습·검증 월, 선택 알고리즘과 모드, 사용자 설정, 활성 탐색 범위와 Trial 수, 선택 지표, 제목과 설명을 복원한다. 현재 목록에서 사라진 항목은 해제한다. |
| 다른 지역 학습 중 새로고침 | 실행 중인 지역의 진행 상황을 먼저 표시한다. 이 화면에서 입력한 값은 임시로 분리하고, 실행 종료 후 새로고침하면 원래 지역의 학습 초안을 복원한다. 직접 지역을 변경하면 입력을 초기화한다. |
| 추천 Trial을 불러온 뒤 새로고침 | 기본 설정으로 열고 원본 Study에서 다시 선택하도록 안내한다. Trial과 학습셋 버전 확인 절차를 유지한다. |
| 원격 요청 화면 새로고침 | 현재 계정의 실행 PC, 최대 예측 시간, 알고리즘과 제목을 복원한다. 저장한 PC가 사라졌으면 직접 다시 선택한다. 피처 조합과 월은 첫 목록 조회 성공 시 복원한다. **학습셋 새로고침**이 실패하면 등록은 막되 실행 PC·알고리즘·제목의 변경은 계속 저장한다. 조회가 다시 성공하면 실패 직전에 선택한 피처 조합에 남아 있는 월만 복원한다. |
| 원격 게시 응답 유실 | 같은 탭에서는 초안 대신 요청 ID와 PC를 복원하고 서버 이력과 대조한다. 미확인 상태에서 신규 등록은 잠긴다. |
| 실행 중 새로 접속 | 서버의 학습·검증 상태와 워크플로우 기록을 표시한다. 실행 중인 검증은 다른 탭에서도 다시 시작할 수 없다. |

저장값은 0.25초 간격으로 비교하고 변경 시에만 쓴다. 마지막 입력 직후 새로고침하거나 저장소 접근이 차단되면 최신 변경이 복원되지 않을 수 있다. 미완성 입력, 열린 상세 패널, 스크롤, 시뮬레이션 재생 위치, 검증 모델 선택과 워크플로우 작성 중인 폼은 전체 새로고침 시 유지 대상에서 제외한다.

### UI 검수 시나리오

- 저장된 선택이 없는 새 탭에서 로컬 학습·워크플로우·원격 요청의 첫 선택이 **120분 · 모델 6개**인지 확인한다. 로컬 학습 화면에 60분 전용 월이 제외되고 60~120분 대여·반납을 포함해 카드가 6개인지 확인한다. 20 Trial이면 최대 120회와 최종 6회를 구분한다.
- 로컬 및 원격 학습 화면에서 30분 또는 60분으로 변경한 뒤 같은 탭에서 새로고침한다. 선택한 시간과 해당 학습셋 목록을 복원해야 한다. 예측 시간이 저장되지 않은 구버전 탭은 60분으로 복원한다.
- 완료 모델이 5개인 실행과 같은 조건에서 **이어서 학습**을 누른다. 복원한 모델 5개와 마지막 모델 1개의 진행 상태, 프로세스 RSS와 임시 디스크 여유 공간을 확인한다.
- **성능 검증 → 서울 Q04 · 공통 평가**에서 Drive 평가셋을 선택한다. 로컬 사본이 없는 PC에서 첫 재채점 후 같은 ID가 한 번만 표시되는지 확인한다. 다른 PC에서는 **평가셋·기록 새로고침** 후 실행자와 점수를 확인한다. 7~12월 피처가 준비된 서울 120분 후보를 함께 재채점하고 저장한 결과에서 월과 평가 항목을 전환한다. 예측 누락 시 전체 대상과 모델별 예측 수는 그대로 보이고 오차 계산의 공통 N은 동일해야 한다. 기존 독립 테스트와 Q04 결과를 섞지 않는다.
- Q04 후보에서 타 지역과 추정 0건 v1 모델을 제외한다. 지역 기록이 없는 기존 서울 모델은 유지한다. 실행 중에는 **모델 새로고침**이 비활성화되고, 종료 후 새 결과 또는 상세 오류가 표시되는지 확인한다. **±1대 이내(%)**와 **±2대 이내(%)**는 재고 표에만 표시하고, 이전 결과에서 빠진 값은 `—`로 표시한다.
- 저장 모델을 선택하고 구간별 학습·검증 MAE, 중요도, 다음 실험 제안을 확인한다. 이전 기록의 진단이 비어 있어도 기존 평가 표가 표시되어야 한다.
- **저장된 학습 설정 → 이 모델 설정으로 새 학습**을 누르면 선택된 학습셋과 월을 유지하고 사용자 정의가 열린다. 반복 횟수를 수정한 뒤 원본 설정이 유지되고 실행 전에는 작업이 시작되지 않는지 확인한다.
- 두 기록의 **모델별 파라미터 비교**에서 변경한 값에 ● 표시가 있는지 확인한다. 재고를 평가한 기록은 시간대별·거치대 수별 표본 수 합이 각각 전체 실측 표본 수와 같아야 한다.
- 서로 다른 최대 예측 시간의 기록을 선택하면 순위 없이 개별 점수를 표시한다. 120분 기록에서 누적 대여·반납과 실측 재고 비교를 각각 확인한다.
- 120분 학습셋의 월을 선택한 뒤 같은 탭을 새로고침한다. 120분과 선택한 월이 복원되는지 확인한다. 60분으로 전환하면 이름이 같은 피처 조합이라도 이전 월 선택이 해제돼야 한다.
- 서로 다른 탭에서 메뉴와 월을 다르게 선택한다. 창 최소화와 탭 전환 후 각 탭의 선택을 확인한다. 같은 탭에서 새로고침한 뒤 사라진 월은 해제되고 나머지는 유지되는지 확인한다.
- 일시적으로 연결을 끊고 복귀한 뒤 Drive 목록을 재조회하지 않는지 확인한다. 60초를 초과해 화면이 만료되면 새 페이지에서 목록을 읽고 선택값을 복원하는지 확인한다.
- 로컬 Drive 조회 실패 중 메뉴와 실행 제목을 바꾼다. 같은 경로에서 **목록 새로고침**이 성공하면 편집값과 공유 학습셋의 유효한 월이 유지되는지 확인한다. 다른 Drive로 변경하거나 장애 중 로컬 학습 월을 선택했다면 이전 공유 월을 적용하지 않는다. 지역 전환 시 해당 지역 목록만 표시되는지 확인한다.
- **워크플로우 → 실행 기록**에서 최종 게시 전의 실행 중인 ID에만 **작업 중지 예약** 버튼이 활성화되는지 확인한다. 중지 예약 중에는 현재 단계의 월·모델·Trial 메시지를 유지하고 작업 중지 예약과 이어 실행 버튼을 모두 비활성화한다. 서버가 종료 처리를 마친 뒤 **정지 완료**를 표시한다.
- 중지 예약 수락 또는 정지 완료 직후 조회에 실패하면 마지막으로 확인한 회차와 결과에 **최신 상태 확인 불가**를 함께 표시한다. 조회가 회복되면 최신 상태로 갱신한다.
- **이어 실행** 직후 새 회차가 기록되기 전에 새로고침해도 **이어 실행 준비 중**을 유지한다. 이어서 조회에 실패해도 이전 정지 안내가 다시 나타나지 않는지, 재개 자체가 실패하면 기존 상태와 오류가 표시되는지 확인한다.
- 정지 클릭 후 접수, 이미 처리 중, 정지 완료, 실행 완료·정지 불가, 요청 실패 안내를 구분한다. 응답 대기 중 실행이 끝나면 최신 서버 상태를 우선 표시한다.
- 로컬 저장 전 정지·실패 시 복구 파일이 남아 있는지 확인한다. 로컬 확정 후에는 같은 실행의 이전 모델 임시 폴더와 대상 월 검증 기록만 정리한다. 다른 실행·다른 월의 기록은 보존하고, 정리 오류가 발생해도 모델과 완료 상태가 유지되는지 확인한다.
- 중지 예약 중 화면을 닫고 다시 접속해 서버 상태를 확인한다. 서버 종료로 잠금이 풀린 기록은 **실행 중단**으로 표시한다. 정지 완료·실패·실행 중단 기록에서 **이어 실행**을 눌러 같은 ID의 실행 횟수가 늘어나는지 확인한다. 저장되지 않은 작업은 다시 계산될 수 있다.
- 재고 검증 오류가 나면 학습 단계에 해당 월의 대여·반납 완료와 재고 실패를 표시하고 공유를 진행하지 않는다. 장애를 해소한 뒤 완료 월은 재사용하고 실패한 월을 다시 검증한다. 원격 Worker와 독립 검증 화면에는 이 버튼을 추가하지 않는다.

- 학습·검증·워크플로우를 각각 실행한 뒤 원래 화면을 닫고 새 화면에서 진행 상태와 중복 실행 차단을 확인한다.

- 한 연도에서 월 하나를 해제한 뒤 다른 연도로 이동했다가 돌아온다. 월 선택, 연도별 개수, 오른쪽 합계가 일치해야 한다.
- 같은 데이터에서 알고리즘과 모드만 바꾼다. 데이터 선택은 유지되고, 해당 알고리즘의 손실함수·파라미터·구간별 모델 카드·요약이 함께 바뀌어야 한다.
- 60분 공통 탐색을 20 Trial로 설정한다. 시작 전에는 최대 80회 학습, 실행 중에는 실제 완료 Trial 수, 완료 후에는 선택한 지표로 정렬한 추천 결과가 보여야 한다.
- 추천 Trial을 바꾼 뒤 설정을 복사하거나 다시 불러온다. 표시된 값, 복사한 값, 재학습에 사용할 값이 같은 Trial을 가리켜야 한다.
- 학습 화면에서 선택한 검증 월은 튜닝에만 쓰고, 최종 테스트는 성능 검증 화면에서 별도 기간으로 수행한다.
