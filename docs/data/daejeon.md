# 대전 타슈 데이터 및 피처 명세서

[문서 목차](../README.md) · [근거 기록 규칙](../README.md#근거-기록-규칙)

대여소 기준판의 적용 월을 확인합니다. 정답 정책 A·B·C를 구분하고 대여·반납 및 순유입량을 평가합니다. 모의 초기 재고를 실측으로 간주하지 않습니다. [공통 학습셋과 정답 선택](../models/supervised.md) · [실행 가이드](../platform/guide.md) · [평가 근거](../experiments/reports/daejeon-supervised.md)

- [원본·정제 데이터와 수록 범위](#원본정제-데이터와-수록-범위) · [대여와 반납 집계 및 결측 처리](#대여와-반납-집계-및-결측-처리) · [입력 열과 정답 열 사전](#입력-열과-정답-열-사전)
- [지역별 월별 파일 점검](#지역별-월별-파일-점검) · [정비·시험 대여소의 판정 근거](#정비시험-대여소의-판정-근거) · [대전 기상·고도·이웃 피처 조건](#대전-기상고도이웃-피처-조건)
- [데이터 조사 근거](#데이터-조사-근거) · [정제 작업별 실행 명령](#정제-작업별-실행-명령)

## 원본·정제 데이터와 수록 범위

### 어디를 열어야 하나

탐색기에서는 공유 Drive의 `bike-ai/regions/daejeon/`을 엽니다. 웹의 공유 폴더에는 두 단계 위인 **`bike-ai`**를 지정합니다. 공휴일 경로는 서울과 공통입니다.

아래 `YYYY-MM`은 파일이 적용되는 월입니다. 2025년 7월 학습 행에는 6월 대여소 기준정보, 7월에 적용할 평소 이용량과 이웃 매핑을 사용합니다. 파일명에 7월이 있다고 7월 거래 전체를 미리 참조하는 것은 아닙니다.

### 기본 실험에 필요한 자료

| 자료 | 대전 폴더 아래 위치 | 먼저 확인할 것 |
|---|---|---|
| 건별 이동 원본 | `raw/bike/rental_history/*타슈*.zip` | 2022.08~2026.10. 파일별 수록 기간이 달라 이벤트 시각으로 분리 |
| 대여소별 10분 실적 | `processed/bike/rental_10min/YYYY-MM.parquet` | 51개월. 거래가 있었던 칸 위주로 저장 |
| 월별 대여소 기준정보 | `processed/bike/station_basics/monthly/monthly.parquet` | 전월 대여소 번호와 격자, 좌표 |
| 학습용 ID | `processed/bike/station_identity_v1/station_identity.parquet` | 같은 번호의 이력을 구분할 내부 ID와 적용 월 |
| 보정본 | `processed/bike/station_rekey_v1/` | 영향받는 월만 보정. 기존 정제 표와 함께 유지 |
| 기록 기반 정답 | `processed/bike/targets/model_c_recorded_v1/YYYY-MM/` | `targets.parquet`과 `manifest.json`의 분할 공백 기준 |
| 평소 이용량 B v2 | `processed/bike/features/rental_profile_b_v2/YYYY-MM.parquet` | 2022.09~2026.10 50개월. 마지막 60~120분 열 확인 |
| 날씨 | `processed/weather/observation_hourly_filled_v1/YYYY.parquet` | 19개 대상 격자. `processed/bike/station/weather_cell_mapping.csv`에 대체 연결 기록 |
| 해면기압 | `processed/weather/sea_level_pressure_hourly/YYYY.parquet` | 2022.01.01~2026.12.13, ASOS 133. 대전 공통값 |
| 고도 | `processed/bike/station_elevation/srtm/station_elevation.parquet` | `raw/terrain/srtm/SRTMGL1.003/N36E127.SRTMGL1.hgt.zip`에서 추출 |
| 공휴일 | **공유 루트** `bike-ai/raw/calendar/holiday/YYYY.json` | 2022~2027년. 날짜와 명칭을 대조 |

#### 이미 계산해 둔 표와 생성 시 계산하는 값

- **미리 준비** · 10분 실적, 학습용 ID, 전월 기준판, 평소 이용량 B v2, 기상과 고도입니다. 최근 이용량과 이웃 표는 선택할 때만 추가로 필요합니다.
- **월별 생성** · 전월 기준판에 10분 시각을 붙이고 달력과 선택 입력을 결합합니다. 120분의 경우 내부 ID 보정본 경로에서는 기존 첫 60분과 같은 판본의 실적으로 마지막 구간을 계산합니다. 별도 확장 정답을 읽는 경로는 `targets/model_c_recorded_v1_120m-v2/`입니다. 기존 60분 파일을 복사해 대체하지 마세요.
- **기간 점검** · 2022년 8월은 이력 시작 월입니다. 전월 기준판과 평소 이용량이 필요한 첫 학습 후보는 9월입니다. 51개월 실적과 50개월 피처는 서로 맞는 수치입니다.

### 확장 후보와 운영용 데이터

| 선택 입력 | `processed/bike/` 아래 위치 | 실시간 제약 |
|---|---|---|
| 자기 대여소 최근 실적 | `features/recent_usage/YYYY-MM.parquet` | 직전 거래의 실제 수신 시각 필요 |
| SD | `mappings/sd/YYYY-MM.parquet` | 가까운 대여소의 최근 실적 필요 |
| OD | `mappings/od/YYYY-MM.parquet` | 이동이 잦은 상대 대여소의 최근 실적 필요 |
| DC 19번 | `mappings/dc/YYYY-MM/neighbors.parquet` | 방향별 이웃의 최근 실적 필요 |

단기예보·행사·공식 기준일별 대여소 자료는 목록에서 확인할 수 있어도 M0 입력에는 없습니다. 내부용 이동량과 국내 DEM도 제외합니다. 과거 대여·반납으로 계산한 순유입은 재배치와 초기 재고를 알려주지 않습니다.

### 웹에서 실제 한 행 확인하기

**데이터 목록·생성 → 보유 데이터 → 정제 → 타슈 대여소별 10분 대여·반납 실적**을 열고 상세에서 파일을 고릅니다. 아래 `ST0004`의 00:00 행은 00:00 이상 00:10 미만에 대여 1건과 반납 0건이 기록된 경우입니다.

![타슈 10분 실적의 파일 선택과 대여소 번호·시각·대여·반납 값](../images/daejeon/row.png)

[대전 자료 등록표](../../src/ai_backend/config/daejeon.toml)에서 이름과 파일 패턴을 확인하고, [월별 생성 코드](../../src/ai_backend/features/daejeon_monthly.py)에서 실제 결합 조건을 확인하세요.

## 대여와 반납 집계 및 결측 처리

### 1. 한 번 탔는데 왜 두 건을 세나

08:09에 A에서 빌려 08:30에 B에 돌려주면 A의 08:00 대여에 1건, B의 08:30 반납에 1건을 더합니다. 자정이나 월말을 넘어도 각 이벤트가 일어난 시각에 넣습니다. 시각은 KST이며 매 칸은 시작을 포함하고 끝을 제외합니다.

관제·정비·시험용으로 **추정한 7개 대여소**와 연결된 이동은 양쪽 모두 기본 집계에서 뺐습니다. 예를 들어 `ST0000 두드림`의 분류는 분석 가정입니다. 따로 모은 내부 이동량을 다시 더하면 정답 기준까지 달라집니다.

### 2. 거래 칸의 네 상태

| 10분 칸 | 예시 | 처리 |
|---|---|---|
| 기록 있음 | 대여 1, 반납 0 | 두 방향 모두 유효. 한쪽의 0도 기록값 |
| 추정 0건 | 실적 행이 없고 V4 조건 충족 | 평소 이용량 B와 정답 B·C에서만 해당 규칙으로 0을 인정. DC 관계 계산에도 별도 적용 |
| 근거 부족 | 신설 직후, 긴 무거래, 월 경계에서 양쪽 확인 불가 | `NULL` 유지 |
| 수집 공백 | 도시 전체 기록이 끊기거나 기준 미달 | 공백을 건너 정상으로 추정하지 않음 |

**V4는 영업 여부를 추정하는 규칙입니다.** 대상일과 장애일을 빼고 해당 월 말까지의 자료에서 이후 최대 28일과 이전 날짜로 56일을 확보합니다. 부족하면 최대 84일 전까지 확인하며 56일을 채우지 못하면 추정하지 않습니다. 이 이력으로 평소 하루 대여와 반납의 합을 구하고, 이용량에 따라 다음 두 조건을 모두 적용합니다.

| 평소 하루 건수 | 최소 활동일 수 | 앞뒤에서 가장 가까운 기록까지 각각 |
|---|---:|---:|
| 10건 미만 | 28일 | 12시간 이내 |
| 10건 이상 50건 미만 | 42일 | 6시간 이내 |
| 50건 이상 | 49일 | 3시간 이내 |

도시 전체 대여와 반납도 각각 비교 가능한 같은 요일·시간대 8개 값의 중앙값 10%와 1건 중 큰 값 이상인지 확인합니다. 2024년 5월 21일~6월 1일과 2025년 2월 26일 15:30~3월 4일 11:00 주변은 원천 공백부터 확인하세요. 학습·검증·테스트 경계를 넘어 뒤쪽 기록을 빌려 오지 않습니다.

뒤쪽 실적을 확인하는 규칙은 이미 끝난 과거 기간과 정답에만 씁니다. 08:10에 08:20을 확인해야 알 수 있는 값은 08:10의 최근 실적으로 쓸 수 없습니다. 추정치가 실제 0건인지 확정할 수 없으므로 [정답 정책](#지역별-월별-파일-점검)과 추정 비율을 함께 기록합니다.

### 독립형 정책의 입력 경계

**04 · 과거 평균과 최근 거래**　`[설계결정]` 위 V4를 [기존 B v2 생성기](../../src/ai_backend/preprocessing/daejeon_profile_b.py)에서 재사용한다. V4의 비교일 56일과 B v2의 적용 월 직전 최대 56일 평균은 서로 다른 계산이다. [프로필 검사](../../src/ai_backend/features/daejeon_context.py)와 [강화학습 어댑터](../../src/ai_backend/rebalancing/adapters/daejeon_average.py)에서 `rental_profile_b_v2`의 대상 월·지역·지점 키·방향·근거 마감·생성 기록·해시를 대조한다. `daejeon_v4_month_end_v1`과 `known_at_month_start`, 예측기 `tashu-b-v2-56d-avg-v1`을 구분한다.

| 상태 | 과거 평균 | 최근 본인·이웃 창과 시민 요청 |
|---|---|---|
| 관측, 0건 포함 | 유효 표본 | 완전히 확인된 창의 성공 거래만 센다. 0건도 유효하다. |
| V4 추정 0건 | 마감까지 근거가 완성된 과거 표본에만 0으로 포함 | 거래·현재 재고·영업 확인·실적 유효 비트를 생성하지 않는다. |
| 미확인 | 합·표본 수에서 제외 | 창의 방향별 누락을 보존한다. 0으로 관측한 것처럼 처리하지 않는다. |

같은 요일·시각에서 시작하고 표본이 없으면 기존 어댑터의 같은 일 유형, 전체 요일 순으로 넓힌다. 같은 슬롯의 합과 유효 표본 수로 가중한다. 끝까지 없으면 전망 미확인이다. 전망은 규칙 C와 트럭 재고 범위에 사용한다. E0-A의 [24열과 이웃](../models/reinforcement.md#e0-a-입력-계약)에 전망을 넣지 않는다. 정책 실행 후에는 정책별로 실현된 거래를 쓴다. 시각별 수신 근거가 없으면 완료된 집계를 잘라 비례 배분하지 않는다. 서울 선택 실험의 과거 평균 4열을 준비하려고 대전 기본 관측에 열을 추가하지 않는다. [정책 계약](../models/reinforcement.md#05-독립-결정과-실행-판본)에 따라 유효성과 누락 사유를 공통 변환기에 제공하고, V4 추정 여부로 별도 정규화 방식을 만들지 않는다.

- 마감 C 이전에 사용 가능한 프로필로만 전망을 만든다. 월말에는 [기존 월 고정 경로](../../src/ai_backend/rebalancing/adapters/average.py)의 다음 날 전망까지 점검한다. 현행 [예측기](../../src/ai_backend/rebalancing/predictors.py)는 기준일 한 날짜에 다음 날 11칸을 보태고, 날짜가 달라지면 호출을 거절하며 월초 마감이 전월이면 빈 전망을 준다. 01시 운영일에 이 인스턴스 하나를 그대로 넘길 수 없다. 판단일별로 호출을 나누고 00시 전체 계획 12칸과 00:50 이후까지 필요한 전망 길이를 먼저 확인한다. 다음 달 00시 판단은 전월 23:58 마감이다. 전월까지 확보한 판본의 유효 범위로 계산하고 차월 파일을 미리 열지 않는다. 이후 마감에서 새 판본의 가용성을 검사한다. 필요한 전망 구간을 채울 수 없으면 해당 의존 판단만 보류하고 판본·사유를 기록한다.
- 연말, 2월 말, 11월 말에도 전망 대상 슬롯의 달력과 입력의 가용 시각, 월 원장 교체 시각을 따로 검사한다. 뒤늦게 도착한 실적·수정본·앞뒤 기록으로 과거 결정을 다시 채우지 않는다. 검증·시험 기간의 실적을 앞선 학습 입력 보정에 쓰지 않는다.

**02 보완·07-3-1·14-3 · 실제 재고 자료**　`[가정]` DJ-B 5대는 공통 출발 조건이다. DJ-A 3대와 DJ-C 7대는 동일 모델의 민감도 범위다. 2대는 저재고 진단에만 쓴다. 12월 수집분은 동절기·수집 시각·대상 지점에 한정된 사후 분포다. 지점 수, 원본 기준 시각·수신 시각, 누락·중복, 0대 비중과 분위수를 시간대별로 기록한다. 11월도 실제 확보 범위와 시각을 확인한 자료만 별도로 다룬다. 9~10월보다 늦은 관측으로 초기값·K·통계·후보·합격선을 맞추지 않는다. 이미 사후 자료를 보고 바꾼 조건은 사용 이력을 공개하고 해당 기간의 독립성부터 재판정한다.

역산은 `과거 S = 현재 S + 구간 성공 대여 − 성공 반납 − 기타 순유입`이다. 트럭·정비·운영 변경과 누락을 모르면 해가 하나로 정해지지 않는다. 같은 지점·시각 범위의 수불 근거가 있는 이력 재현에만 쓰고, 음수를 잘라 보정하거나 DJ 초기값과 섞지 않는다. 실측·역산 추정·합성을 구분해 [첫 관측과 이월](../simulation/rebalancing.md#대전-독립형-운영일)에 전달한다.

### 3. 자기 대여소 이용량

#### 최근 실제 기록

08:10 기준 직전 10분은 08:00~08:10, 30분은 07:40~08:10, 60분은 07:10~08:10입니다. 각각 1·3·6칸이 모두 기록된 창만 합칩니다. 직전 10분만 있고 30분이 비는 것은 가능한 결과입니다.

#### 평소 이용량 B v2 · 과거 같은 요일과 시각

적용 월 시작 전 최대 56일에서 같은 요일과 10분 시간대를 찾습니다. 과거의 빈 칸에는 V4를 적용합니다. 한 날짜에서 해당 구간의 칸이 전부 유효해야 그 날짜가 평균에 들어갑니다. 각 구간별로 유효한 날짜 수와 그 안에서 추정한 칸 비율을 함께 남깁니다.

예를 들어 과거 화요일 8일의 08:10~08:40이 유효하고 24칸 중 11칸을 추정했다면 표본 수는 8, 추정 비율은 11/24입니다. 60~90분은 패턴을 설명하는 보조 입력입니다. 60~120분 정답과 중복 합산하지 않습니다.

#### 출퇴근 순유입량

월~금 07~09시와 17~19시는 과거의 반납량에서 대여량을 뺀 값을 표본 수로 가중 평균합니다. 양수면 들어오는 쪽이 많습니다. 해당 시간 밖의 0과 표본이 부족한 결측을 구분합니다.

### 4. 이웃을 고르는 일과 이웃의 거래를 합치는 일

| 그룹 | 이웃을 선정하는 자료 | 선택 규칙 |
|---|---|---|
| SD | 전월 좌표 | 1km 이내 가까운 순 최대 10곳 |
| OD | 월초 전에 완료한 직전 최대 12개월의 이동 | 양방향 건수 합계 상위 10곳까지 |
| DC 19번 | 직전 최대 12개월의 시간별 이용량 | 두 곳 모두 전부 추정인 시간 제외. 공통 168시간 이상, 피어슨 상관계수 0.5 이상, 대여·반납별 최대 10곳 |

SD·OD는 기본 선정 표시가 붙은 이웃을 사용합니다. 이후 매 예측 시각마다 각 이웃의 유효한 직전 10·30·60분 값을 방향별로 합칩니다. 기여한 이웃이 하나도 없으면 결측입니다. 전체 이웃이 0건을 기록한 경우와 구분하세요.

### 5. 위치·달력·기상

- **위치** · 전월 기준판과 내부 ID v1을 연결합니다. 외부 번호는 결합에 남기고 모델에는 `model_station_id`를 넣습니다. 고도는 NASA SRTM에서 가져옵니다.
- **달력** · 월요일은 1, 일요일은 7입니다. 하루를 0~143번으로 나누며 08:10은 49번입니다. 공휴일명은 비공휴일에 비어 있어도 정상입니다.
- **날씨** · 08:00과 08:50 모두 07:00 실황을 참조합니다. 행정동이 없는 4개 격자는 지정한 대체 격자를 사용합니다. 기온과 습도만 같은 관측원에서 앞선 2시간 이내 값을 보완합니다. 강수량 결측을 맑음으로 바꾸지 않습니다.
- **기압** · ASOS 대전 133의 해면기압을 1시간 늦춰 연결합니다. QC 0 또는 공란이고 900~1,100hPa 범위인 값만 사용합니다.

### 6. 사용하려는 입력이 보이지 않을 때

먼저 지역·최대 예측 시간·적용 월을 확인하고, 전월 기준판과 정제본의 판본을 대조합니다. 1월은 전년 12월 경계와 날씨 파일도 살펴봅니다. [지역별 작업 기록](#정비시험-대여소의-판정-근거)에 남은 보정 범위와 [실제 조합 규칙](../../src/ai_backend/features/daejeon_monthly.py)을 확인한 뒤 필요한 월만 다시 만드세요.

## 입력 열과 정답 열 사전

### 예시 한 행부터 읽기

2025년 7월 15일 화요일 08:10, 타슈 ST0193의 전체 피처 조합 M6에서 가져온 행입니다. `features.parquet`의 70열 중 외부 번호·시각·기준판 월을 빼면 모델 입력은 67열입니다. 아래 소수는 다섯째 자리까지 표시합니다.

**이 행 해석** · 직전 10분에 1대가 들어왔습니다. 평소 이 시각부터 30분 동안 대여 1.25건과 반납 1.875건이 있었지만 이 날은 실제로 4대를 빌리고 1대를 반납했습니다. 평소 평균은 피처, 그날 이후 실적은 정답으로 분리합니다.

### M0 · 기본 실험 입력 43열

#### 결합 키·위치·달력·기상

첫 3개는 확인용 열이고 이후 18개가 입력입니다. `weekday`와 `slot_10min`은 필수 정보에 포함됩니다.

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `station_no` | 결합용 외부 번호 | ST0193 |
| `prediction_at_kst` | 기준 시각 KST | 2025-07-15 08:10:00 |
| `snapshot_month` | 대여소 기준판 월 | 2025-06 |
| `nx` | 기상 격자 X | 67 |
| `ny` | 기상 격자 Y | 101 |
| `weekday` | 요일 (월 1~일 7) | 2 |
| `slot_10min` | 자정부터 10분 칸 번호 | 49 |
| `srtm_elevation_m` | NASA 고도 m | 48 |
| `model_station_id` | 학습용 범주 ID | DJ_202208_ST0193 |
| `month_of_year` | 월 1~12 | 7 |
| `season` | 봄 1·여름 2·가을 3·겨울 4 | 2 |
| `is_weekend` | 토·일 여부 | false |
| `is_holiday` | 공휴일 여부 | false |
| `holiday_name` | 공휴일명 | `NULL` |
| `is_substitute_holiday` | 대체공휴일 여부 | false |
| `sea_level_pressure_hpa` | 해면기압 hPa | 994.8 |
| `temperature_c` | 기온 °C | 21.1 |
| `precipitation_1h_mm` | 직전 한 시간 강수량 mm | 0 |
| `relative_humidity_pct` | 상대습도 % | 93 |
| `wind_speed_ms` | 풍속 m/s | 0.8 |
| `precipitation_type` | 강수형태 코드 (0은 없음) | 0 |

#### 평소 이용량 B v2 · 평균과 출퇴근 15열

아래 구간의 시작점은 과거 같은 요일의 08:10입니다. 순유입은 반납에서 대여를 뺍니다. 60~90분은 60~120분 안에 포함됩니다.

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `avg_rental_10min` | 평소 10분 대여 건수 | 0 |
| `avg_return_10min` | 평소 10분 반납 건수 | 0.5 |
| `commute_net_inflow` | 출퇴근 순유입량 | 0.01042 |
| `avg_rental_0_30` | 0~30분 평소 대여 건수 | 1.25 |
| `avg_return_0_30` | 0~30분 평소 반납 건수 | 1.875 |
| `avg_net_inflow_0_30` | 0~30분 평소 순유입 건수 | 0.625 |
| `avg_rental_30_60` | 30~60분 평소 대여 건수 | 3 |
| `avg_return_30_60` | 30~60분 평소 반납 건수 | 2.625 |
| `avg_net_inflow_30_60` | 30~60분 평소 순유입 건수 | -0.375 |
| `avg_rental_60_90` | 60~90분 평소 대여 건수 | 3 |
| `avg_return_60_90` | 60~90분 평소 반납 건수 | 2.375 |
| `avg_net_inflow_60_90` | 60~90분 평소 순유입 건수 | -0.625 |
| `avg_rental_60_120` | 60~120분 평소 대여 건수 | 5.25 |
| `avg_return_60_120` | 60~120분 평소 반납 건수 | 3.875 |
| `avg_net_inflow_60_120` | 60~120분 평소 순유입 건수 | -1.375 |

#### 평소 이용량의 근거 10열

비율은 0~1입니다. 첫 30분 표본이 8일이고 추정 0건 비율이 약 0.458이면 24칸 중 11칸을 추정했다는 뜻입니다.

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `sample_count` | 10분 과거 유효 날짜 수 | 8 |
| `estimated_zero_ratio_10min` | 10분 과거 추정 0건 칸 비율 | 0.625 |
| `sample_count_0_30` | 0~30분 과거 유효 날짜 수 | 8 |
| `estimated_zero_ratio_0_30` | 0~30분 과거 추정 0건 칸 비율 | 0.45833 |
| `sample_count_30_60` | 30~60분 과거 유효 날짜 수 | 8 |
| `estimated_zero_ratio_30_60` | 30~60분 과거 추정 0건 칸 비율 | 0.16667 |
| `sample_count_60_90` | 60~90분 과거 유효 날짜 수 | 8 |
| `estimated_zero_ratio_60_90` | 60~90분 과거 추정 0건 칸 비율 | 0.16667 |
| `sample_count_60_120` | 60~120분 과거 유효 날짜 수 | 8 |
| `estimated_zero_ratio_60_120` | 60~120분 과거 추정 0건 칸 비율 | 0.27083 |

### 자기 대여소 · 최근 이용량 6열

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `rental_last_10m` | 직전 10분 대여 (건) | 0 |
| `return_last_10m` | 직전 10분 반납 (건) | 1 |
| `rental_last_30m` | 직전 30분 대여 (건) | `NULL` |
| `return_last_30m` | 직전 30분 반납 (건) | `NULL` |
| `rental_last_60m` | 직전 60분 대여 (건) | `NULL` |
| `return_last_60m` | 직전 60분 반납 (건) | `NULL` |

### SD · 거리로 선정한 이웃 6열

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `sd_rental_sum_10m` | 직전 10분 대여 이웃 합계 (건) | 1 |
| `sd_rental_sum_30m` | 직전 30분 대여 이웃 합계 (건) | `NULL` |
| `sd_rental_sum_60m` | 직전 60분 대여 이웃 합계 (건) | `NULL` |
| `sd_return_sum_10m` | 직전 10분 반납 이웃 합계 (건) | 1 |
| `sd_return_sum_30m` | 직전 30분 반납 이웃 합계 (건) | `NULL` |
| `sd_return_sum_60m` | 직전 60분 반납 이웃 합계 (건) | `NULL` |

### OD · 이동 이력으로 선정한 이웃 6열

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `od_rental_sum_10m` | 직전 10분 대여 이웃 합계 (건) | 5 |
| `od_rental_sum_30m` | 직전 30분 대여 이웃 합계 (건) | 6 |
| `od_rental_sum_60m` | 직전 60분 대여 이웃 합계 (건) | `NULL` |
| `od_return_sum_10m` | 직전 10분 반납 이웃 합계 (건) | 1 |
| `od_return_sum_30m` | 직전 30분 반납 이웃 합계 (건) | 2 |
| `od_return_sum_60m` | 직전 60분 반납 이웃 합계 (건) | `NULL` |

### DC · 수요 상관으로 선정한 이웃 6열

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `dc_rental_sum_10m` | 직전 10분 대여 이웃 합계 (건) | `NULL` |
| `dc_rental_sum_30m` | 직전 30분 대여 이웃 합계 (건) | `NULL` |
| `dc_rental_sum_60m` | 직전 60분 대여 이웃 합계 (건) | `NULL` |
| `dc_return_sum_10m` | 직전 10분 반납 이웃 합계 (건) | `NULL` |
| `dc_return_sum_30m` | 직전 30분 반납 이웃 합계 (건) | `NULL` |
| `dc_return_sum_60m` | 직전 60분 반납 이웃 합계 (건) | `NULL` |

### 추가 실험에서 만나는 열

M1은 M0에서 근거 10열을 제외합니다. M2~M5는 각각 M0에 최근 이용량·SD·OD·DC 중 한 그룹만 추가하며, M6는 네 그룹을 모두 씁니다. 이웃 합계의 결측은 [선정 기준과 직전 실적](#대여와-반납-집계-및-결측-처리)을 함께 확인합니다. 결측을 일괄 0으로 채우면 유효한 이웃이 없는 경우를 구별할 수 없습니다.

### 정답과 진단 열

같은 `station_no × prediction_at_kst`로 `targets.parquet`을 찾습니다. 아래는 정답 C의 예입니다. **아래 열은 어떤 것도 피처에 넣지 않습니다.**

| 열 이름 | 뜻 | 실제 값 |
|---|---|---:|
| `target_rental_0_30` | 0~30분 대여 정답 (건) | 4 |
| `target_return_0_30` | 0~30분 반납 정답 (건) | 1 |
| `estimated_slots_0_30` | 0~30분 정답 중 추정한 칸 수 | 0 |
| `weight_0_30` | 0~30분 학습 가중치 | 1 |
| `target_rental_30_60` | 30~60분 대여 정답 (건) | 2 |
| `target_return_30_60` | 30~60분 반납 정답 (건) | 3 |
| `estimated_slots_30_60` | 30~60분 정답 중 추정한 칸 수 | 0 |
| `weight_30_60` | 30~60분 학습 가중치 | 1 |
| `target_rental_60_120` | 60~120분 대여 정답 (건) | 5 |
| `target_return_60_120` | 60~120분 반납 정답 (건) | 3 |
| `estimated_slots_60_120` | 60~120분 정답 중 추정한 칸 수 | 1 |
| `weight_60_120` | 60~120분 학습 가중치 | 0.5 |

마지막 구간에 추정한 칸이 하나 있어서 마지막 모델 두 개에만 0.5가 적용됩니다. 예측 시점부터 누적한 대여·반납은 30분 4·1건, 60분 6·4건, 120분 11·7건입니다. 누적 순유입은 각각 −3·−2·−4대입니다.

## 지역별 월별 파일 점검

단일 정답 학습셋과 이전 화면 예시도 포함합니다. 공통 학습셋 v2에서는 학습 시점에 정답 정책을 고릅니다.

### 1. 이미 만들어진 월부터 찾기

상단에서 **대전 · 120분 · 모델 6개**를 고릅니다. **학습 → 학습셋 새로고침**에서 학습셋 위치를 바꿔 로컬과 공유 자료를 확인합니다. 피처 조합과 검증 월 목록에서 2025-06과 2025-07이 같은 조합인지 확인하세요. 둘 다 있으면 [첫 학습](../platform/guide.md#대전-타슈-학습과-재개)으로 넘어갑니다.

| 위치 | 120분 학습셋 경로 |
|---|---|
| 로컬 기본값 | `data/training_sets/horizon-120m-v2/regions/daejeon/<조합>/YYYY-MM/` |
| 공유 Drive | `bike-ai/regions/daejeon/training_sets/horizon-120m-v2/<조합>/YYYY-MM/` |

날짜만 같아도 60분, 과거 8개 모델용 데이터, 내부 ID 미적용본, 정답 A·B·C, 평소 이용량 B v1·v2가 서로 다를 수 있습니다.

### 2. 빠진 월만 생성하기

1. **데이터 목록·생성**에서 Drive 루트에 `bike-ai`를 지정하고 **목록 새로고침**을 누릅니다.
2. **생성할 월**에서 2025-06을 선택하고 **대전 정답 정책 → C**를 선택합니다. 기본 선택 A를 그대로 두지 마세요.
3. 아래 체크리스트에 맞춰 선택합니다. **월별 데이터셋 생성**을 누르고 품질 결과를 확인합니다.
4. 2025-07도 같은 조건으로 생성합니다. 대전의 이 탭에서는 로컬에 저장됩니다. 일괄 실행·공유가 필요하면 **워크플로우**의 생성·검사·게시 단계를 사용합니다.

![대전 120분과 생성할 월, 정답 C를 선택한 실습 화면](../images/daejeon/catalog.png)

#### M0 체크리스트

필수 입력인 전월 기준정보와 모델 C 기록 기반 정답은 유지합니다. 아래 12개를 추가하면 기본 5열에 38열이 붙습니다.

| 선택할 묶음 | 등록 ID | 추가 열 |
|---|---|---:|
| 월·계절·주말 여부·공휴일과 대체공휴일 | `month` · `season` · `weekend` · `holidays` | 6 |
| 격자 날씨·강수형태·해면기압 | `weather` · `precipitation` · `pressure` | 6 |
| NASA SRTM 대여소 고도 | `srtm_elevation` | 1 |
| 평소 10분 대여·반납량과 출퇴근 순유입 | `profile_avg` · `commute` | 3 |
| 평소 구간별 이용량과 순유입 | `profile_windows` | 12 |
| 표본 수와 추정 0건 비율 | `profile_quality` | 10 |

`recent_usage`, `sd`, `od`, `dc`는 첫 실습에서는 해제합니다. 네 가지 모두 체크하면 전체 67열입니다.

![사용 가능 입력 중 달력·날씨·기압·평소 이용량 선택과 열 설명](../images/daejeon/features.png)

### 3. 0건 설정은 안내 문구로 구별하기

| 정책 | 10분 칸이 기록 1건 → 추정 0건 → 기록 2건이면 | 학습 가중치 |
|---|---|---|
| A · 기록만 | 해당 방향의 30분 정답 결측 | 학습 제외 |
| B · 추정 0건 포함 | 3건 | 1 |
| C · 추정 구간 학습 가중치 0.5 | 3건 | 0.5 |

전부 기록된 구간은 세 정책 모두 가중치 1입니다. 한 칸이라도 근거가 부족하면 그 구간은 모두 결측입니다. C는 몇 칸을 추정해도 구간별 0.5를 한 번만 적용합니다. 검증은 가중치를 쓰지 않습니다. 평소 이용량 B v2는 세 정책과 독립적입니다.

### 4. 생성 후 확인하기

예시 조합명은 `features-dj3-mo-se-we-el-cm-ho-wx-pt-pr-pa-pw-pq-id_v1-daejeon_c_v1`입니다. 실제 조합은 [조합명 계산 코드](../../src/ai_backend/features/dataset_catalog.py)와 월별 명세에서 확인합니다.

| 파일 | 확인할 내용 |
|---|---|
| `features.parquet` | M0는 키·시각·기준판 월 포함 46열. 학습 입력은 43열 |
| `targets.parquet` | 120분 정답 6열과 정책 C의 구간별 추정 칸 수·가중치 |
| `manifest.json` | 지역, 월, 학습셋 ID, 내부 ID, 피처 조합, 정답 정책과 기준, 예측 시간 |
| `quality.json` | 키 중복·피처별 결측·구간별 유효 정답. 학습 경계 처리 후 표본 수와 구분 |

### 5. 선택할 수 없을 때

| 현상 | 점검 순서 |
|---|---|
| 대전 선택지 없음 | 루트 아래 `regions/daejeon/`이 있는지 확인하고 새로고침 |
| 정책 선택이나 마지막 구간 없음 | [대전 첫 실행의 버전 확인](../platform/guide.md#대전-타슈-첫-실행)과 최대 예측 시간 확인 |
| 특정 묶음만 비활성 | 입력 설명에 나온 파일과 정제 명세, 전월 기준정보, 누락 월 확인 |
| 6월과 7월이 다른 조합에 표시 | 두 달의 정답 정책·ID·평소 이용량 버전 대조. 빠진 조합만 새로 생성 |
| 같은 이름의 다른 결과가 이미 존재 | 원본과 명세를 보존하고 [별도 출력 폴더](../platform/guide.md)에서 재현 |

## 정비·시험 대여소의 판정 근거

**현행 정제 규칙** — 출발 또는 도착이 아래 ID 중 하나이면 해당 이력의 대여와 반납을 모두 제외했다. 일반 대여소 쪽 이벤트도 빠진다. 시민 이용 수요와 내부 이동을 분리하려고 적용한 가정이다. 공개 대여이력에는 이용자 유형과 이동 목적이 없으므로 제외한 115만여 건을 모두 정비·재배치로 확정할 수 없다.

| ID | 이력상 명칭 | 양쪽 등장 횟수 | 확인 근거 |
|---|---|---:|---|
| ST0000 | 두드림 | 220 | 수선용으로 추정. 아래 근거와 한계 참조 |
| ST0001 | 타슈관제센터 정비입고·정비대기 | 196,208 | 2026-06-24 위치 자료에도 정비대기로 등록 |
| ST1097 | 타슈관제센터(144) | 50 | 2022-08 이력 명칭 |
| ST1219 | 대전교통공사 대여소 테스트 | 28 | 2023-07 이력 명칭 |
| ST1220 | 타슈관제센터 | 1,094,178 | 위치 자료에 타슈관제센터(외삼기지정문)로 등록. 일반 이용 가능 여부 미확인 |
| ST1418 | 타슈 시험용 대여소 | 1,637 | 위치 자료에도 시험용으로 등록 |
| ST1536 | 두드림 수선 대여소 | 28 | 위치 자료에도 수선용으로 등록 |

등장 횟수는 원본에서 출발과 도착을 각각 센 값이다. 두 지점이 모두 목록에 있는 이동도 제외 이력 건수에서는 한 번만 센다. [대전시 위치 현황](https://www.data.go.kr/data/15062798/fileData.do)에서 ST0001·ST1220·ST1418의 주소는 유성구 외삼동 421로 같다.

**ST0000의 불확실성** — 관련 이동 127건 중 93건은 출발과 도착이 모두 ST0000이었다. 주소는 125건이 장대동 336-3이고 2026년 1월의 2건만 ST1536과 같은 지족동 893-3이었다. [대전시설관리공단의 과거 공개 문서](https://www.djsiseol.or.kr/portal/member_0201_old07.asp)에 ㈜두드림이 타슈 시스템 유지관리 업체로 나온다. 이 자료만으로 ST0000의 전체 기간 용도를 확정할 수 없다.

**검토 제안** — 원본은 보존했다. 제외 이동 별도 Parquet은 아직 만들지 않았다. 특히 영향이 큰 ST1220은 운영기관에 이용 제한 여부를 확인하고, 양쪽 제외와 일반 대여소 쪽 이벤트 유지 결과를 같은 검증 표본에서 비교한다. 기준을 바꾸면 정제본과 학습셋 버전을 구분한다.

## 대전 기상·고도·이웃 피처 조건

### 대전 달력·기상·이용량 학습 피처 선택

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

### 대전 고도 및 SD·OD·DC 학습 피처 선택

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

## 데이터 조사 근거

[초기 집계와 수집 공백, 기상 및 이웃 매핑 검토 기록](https://github.com/MoDuTa/ai-backend/blob/95a8ebaa1826fcb0ed7ca6f63505b0f404858310/daejeon.md)

## 정제 작업별 실행 명령

저장소 루트의 PowerShell에서 실행합니다. `$drive`는 이 PC의 `bike-ai` 루트입니다. 기존 결과를 덮어쓰기 전에 원본 판본과 출력 경로를 확인하세요.

### 대전 타슈 대여·반납 10분 집계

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

### 대전 타슈 모델 C 정답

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

### 대전 타슈 최근 대여·반납량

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

### 대전 타슈 평소 대여·반납량

새 대전 학습셋은 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`의 월별 Parquet와 `manifest.json`을 읽습니다. 각 이력 월의 말까지 V4로 빈 칸을 판정하고, 적용 월 전월 기준의 내부 ID로 과거 장소를 연결합니다. 이전 84일의 활동을 참조하는 V4 판정과 최대 56일의 평균 계산 기간을 구분합니다. 대전 전체 대여 공백은 제외합니다. 미확인 칸은 0으로 채우지 않습니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v1"
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v2" --include-120m
```

새 출력 폴더에만 저장합니다. 10분은 `sample_count`, `estimated_zero_ratio_10min`을 사용하고 30분은 `sample_count_*`, `estimated_zero_ratio_*`에 `0_30`, `30_60`, `60_90`을 붙입니다. 평균과 표본 수·비율은 각각 선택할 수 있습니다.

`--include-120m`은 B v2를 생성합니다. 기존 열과 60~90분 통계를 보존하고 기준 시각 60분 후부터 120분 후 직전까지의 대여·반납·순유입 평균, 표본 수, 추정 0건 비율을 추가합니다. 같은 과거 날짜의 10분 칸 6개가 모두 유효해야 한 표본으로 셉니다. 2회 중 총 3칸을 추정했다면 비율은 3/12입니다. 표본이 없으면 표본 수는 0이고 나머지 네 값은 결측입니다.

공유할 때는 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`에 월별 Parquet와 `manifest.json`을 함께 둡니다. 보유 데이터 목록에는 B v1과 v2가 별도로 표시됩니다. 월별 생성과 워크플로우에서는 v2를 사용합니다. 파일이나 필수 열이 없으면 평소 이용량 항목에 사유를 표시합니다. 이전 학습셋의 조회는 계속 지원합니다.

#### 기존 기록 기반 A 재현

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

### 대전 타슈 대여소 기준정보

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

#### 타슈 거치대와 대여 가능 재고

기존 [공공데이터포털 대전광역시 타슈정보 API](https://www.data.go.kr/data/15109253/openapi.do) 호출 조사에서 202건의 연도 필드는 2009~2015년이었습니다. 거치대 수(`dfrCo`)는 총 2,602개, 평균 약 12.88개, 중앙값 13개, 최솟값 0개, 최댓값 28개였습니다. 현재 대여 가능 재고 필드는 없었습니다.

과거 키오스크 기반 설비 자료로 추정합니다. 현행 전체 대여소의 운영 규모를 대표하기 어려워 강화학습 거치대 입력에서 제외합니다. 기존 조사에서 확인한 [타슈 공식 실시간 API](https://bikeweb.tashu.or.kr/noticeDetail.do?seq=50)의 `parking_count`는 대여 가능한 자전거 수입니다. [DJ-E 초기 재고](../experiments/plan.md#05-1-대전-f-초기-재고-선택안)에서는 관측값으로, 기존 CAP 후보에서는 재고 분포 자료로만 사용합니다.

[타슈 실시간 자료](https://bikeweb.tashu.or.kr/main.do)의 `name_cn`은 중문명 필드입니다. 이 필드에 적힌 시설 규격은 [시설 규모 추정값 R](../experiments/plan.md#05-2-3-대전-f-모의-거치대-선택)의 근거로만 사용합니다. `parking_count`와 `name_cn` 모두 공식 물리적 거치대 수를 나타내지 않습니다.

#### 대전 시설 규모 자료 확보율

신규 독립형의 07-2에서는 적격 학습일과 운영 대상 지점을 먼저 고정합니다. [R 산출과 판정](../experiments/plan.md#대전-모의-거치대-비교)에 따라 내부 ID·위치·적용일이 일치하고 규격 합계가 검증된 양의 정수만 유효합니다. 적용 구간별로 원본 시점·수집 시각·판정 사유·지점 목록과 해시를 보관합니다. 사후 수집 자료로 과거 시설을 가정하면 사후 모의 조건임을 표시합니다. 미래 수집값을 당시 관측값으로 소급하지 않습니다.

- **지점 확보율**은 유효 R 지점 수를 전체 대상 지점 수로 나눕니다. **이용량 가중 확보율**은 원 요청의 출발지와 예정 반납지를 각각 기준으로 유효 R에 연결된 건수를 해당 방향 전체 건수로 나눕니다. 우회·포기 등 정책 결과로 분모를 줄이지 않습니다. 분모 0은 미산출입니다.
- 전체와 행정구별 분자·분모, 미연결·결측·합계 불일치·시점 불명 목록을 남깁니다. V4 추정 0건, 실시간 재고, 시험 CSV의 10은 R의 근거에서 제외합니다. [자료가 부족할 때의 승인 절차](../experiments/plan.md#대전-cap-예외와-재고-충돌-선정)는 별도로 적용합니다.

### 대전 타슈 월별 거리 이웃 (SD)

[거리 매핑 모듈](../../src/ai_backend/preprocessing/daejeon_sd.py)은 `station_basics`의 manifest와 월별 좌표 해시를 대조합니다. 기존 결과를 보호하기 위해 새 출력 폴더를 지정합니다.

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

### 대전 타슈 월별 이동 이웃 (OD)

[OD 정제 모듈](../../src/ai_backend/preprocessing/daejeon_od.py)은 출발과 도착이 연결된 원본 ZIP을 읽습니다. `--trips`는 원본 판본과 내부 대여소 제외 기준을 대조할 10분 집계 manifest 폴더입니다. Drive 대신 동일한 원본과 manifest의 로컬 복사본도 사용할 수 있습니다. 출력은 새 폴더를 지정합니다.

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

### 대전 타슈 활동 분포 분석

[분석 스크립트](../../scripts/daejeon_activity.py)는 학습 기간(2022-08~2025-06)의 10분 실적과 manifest를 읽습니다. 도시 전체 대여 공백이 일부라도 걸친 날짜는 제외합니다. 출력은 새 폴더를 지정합니다.

```powershell
uv run --locked python scripts/daejeon_activity.py `
    "$drive/regions/daejeon/processed/bike/rental_10min" `
    "data/daejeon/activity"
```

- `stations.csv`와 `station_hour.csv`는 대여소별 활동일·무기록 구간과 시간대별 거래 기록률입니다. `summary.csv`, `hourly.csv`, `gap_distribution.csv`, `active_days.csv`, `weekly.csv`에 그룹 요약과 분포를 저장합니다. `manifest.json`에 분석 기간·제외일·해시를 기록합니다.
- [해석 기준](https://github.com/MoDuTa/ai-backend/blob/95a8ebaa1826fcb0ed7ca6f63505b0f404858310/daejeon.md#3단계-사전-분석-결과-2026-12-15)을 참고하세요. 기간 전체를 사용한 탐색용 통계이며 학습 피처나 0건 판정표에 직접 사용하지 않습니다.

### 대전 타슈 DC용 차등 0건 추정 실험

[대전 추정 모듈](../../src/ai_backend/preprocessing/daejeon_rental_status.py)은 대여소 간 수요 상관관계(DC)를 연구하기 위한 사후 분석용입니다. 과거 10분 실적은 그대로 보존합니다. 출력은 새 로컬 폴더를 지정합니다.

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

### 대전 타슈 DC용 시간별 이용량

[시간별 집계 모듈](../../src/ai_backend/preprocessing/daejeon_demand_hourly.py)은 3단계 판정 폴더의 월별 Parquet, `comparison.csv`, `manifest.json`을 읽습니다. 출력은 새 로컬 폴더를 사용합니다.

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

### 대전 타슈 DC 이웃 비교 실험

[5단계 비교 모듈](../../src/ai_backend/preprocessing/daejeon_dc.py)은 4단계 시간별 집계와 타슈 10분 실적의 월별 Parquet 및 각 폴더의 `manifest.json`을 읽습니다. 두 입력 모두 로컬에 준비하고 출력은 새 경로를 지정합니다.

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
- 비교용 산출물은 로컬에만 저장합니다. 이웃이 없는 경우와 거래가 0건인 경우를 구분합니다. 기준별 결과와 제약은 [대전 작업 기록](#정비시험-대여소의-판정-근거)에 있습니다.

### 대전 타슈 DC 11번과 19번 재검토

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

### 대전 타슈 19번 기준 월별 DC 매핑

[대전 DC 매핑 모듈](../../src/ai_backend/preprocessing/daejeon_dc_mapping.py)은 재검토에서 선택한 19번만 저장합니다. 5·6단계 비교 실험의 학습 기간 제한은 유지합니다. 아래 명령은 기존 2022-08~2025-06 시간별 집계가 있을 때 이어서 15개월분을 준비하고 50개 적용 월을 계산합니다. 이미 생성된 입력은 해당 단계를 생략하고 재실행 결과는 새 폴더에 저장합니다.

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

### 대전 NASA SRTM 고도 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_srtm --drive-root "$drive"
```

`$drive`는 `bike-ai` 루트입니다. 대전은 `regions/daejeon/` 아래 `raw/terrain/srtm/SRTMGL1.003/N36E127.SRTMGL1.hgt.zip`과 `processed/bike/station_basics/monthly/monthly.parquet` 및 기준판 검증 기록을 사용합니다. 대여소 ID의 앞자리 0과 내부용 제외 표시를 유지합니다. 대전 월별 학습셋은 기준판과 검증 기록을 임시 폴더에 복사하고 학습셋 출처에 기록할 SHA-256과 대조합니다. 격자와 고도는 같은 사본으로 계산하고, 복사 중 판본이 달라지면 생성을 중단합니다. 각 기준월의 위치에 가장 가까운 표본을 골라 `elevation_m`에 저장하고, 같은 거리면 남쪽·동쪽 표본을 선택합니다. 좌표나 고도가 없는 경우 `elevation_status`에 사유를 남깁니다.

거래로 추정한 좌표는 다음 달 1일부터 적용합니다. 당시 원본 공개 시각은 확인되지 않았습니다. 동일한 결과는 재사용하고 입력 또는 결과가 달라지면 기존 파일을 덮어쓰지 않습니다. 대전 보유 데이터에서 원본과 정제본을 조회할 수 있습니다.

### 대전 ASOS 해면기압 정제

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

### 대전 초단기실황 시간별 정제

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
