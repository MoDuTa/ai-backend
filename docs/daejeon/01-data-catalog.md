# 01 · 대전 데이터 목록과 읽는 법

## 어디를 열어야 하나

탐색기에서는 공유 Drive의 `bike-ai/regions/daejeon/`을 엽니다. 웹의 공유 폴더에는 두 단계 위인 **`bike-ai`**를 지정합니다. 공휴일 경로는 서울과 공통입니다.

아래 `YYYY-MM`은 파일이 적용되는 월입니다. 2025년 7월 학습 행에는 6월 대여소 기준정보, 7월에 적용할 평소 이용량과 이웃 매핑을 사용합니다. 파일명에 7월이 있다고 7월 거래 전체를 미리 참조하는 것은 아닙니다.

## 기본 실험에 필요한 자료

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

### 이미 계산해 둔 표와 생성 시 계산하는 값

- **미리 준비** · 10분 실적, 학습용 ID, 전월 기준판, 평소 이용량 B v2, 기상과 고도입니다. 최근 이용량과 이웃 표는 선택할 때만 추가로 필요합니다.
- **월별 생성** · 전월 기준판에 10분 시각을 붙이고 달력과 선택 입력을 결합합니다. 120분의 경우 내부 ID 보정본 경로에서는 기존 첫 60분과 같은 판본의 실적으로 마지막 구간을 계산합니다. 별도 확장 정답을 읽는 경로는 `targets/model_c_recorded_v1_120m-v2/`입니다. 기존 60분 파일을 복사해 대체하지 마세요.
- **기간 점검** · 2022년 8월은 이력 시작 월입니다. 전월 기준판과 평소 이용량이 필요한 첫 학습 후보는 9월입니다. 51개월 실적과 50개월 피처는 서로 맞는 수치입니다.

## 확장 후보와 운영용 데이터

| 선택 입력 | `processed/bike/` 아래 위치 | 실시간 제약 |
|---|---|---|
| 자기 대여소 최근 실적 | `features/recent_usage/YYYY-MM.parquet` | 직전 거래의 실제 수신 시각 필요 |
| SD | `mappings/sd/YYYY-MM.parquet` | 가까운 대여소의 최근 실적 필요 |
| OD | `mappings/od/YYYY-MM.parquet` | 이동이 잦은 상대 대여소의 최근 실적 필요 |
| DC 19번 | `mappings/dc/YYYY-MM/neighbors.parquet` | 방향별 이웃의 최근 실적 필요 |

단기예보·행사·공식 기준일별 대여소 자료는 목록에서 확인할 수 있어도 M0 입력에는 없습니다. 내부용 이동량과 국내 DEM도 제외합니다. 과거 대여·반납으로 계산한 순유입은 재배치와 초기 재고를 알려주지 않습니다.

## 웹에서 실제 한 행 확인하기

**데이터 목록·생성 → 보유 데이터 → 정제 → 타슈 대여소별 10분 대여·반납 실적**을 열고 상세에서 파일을 고릅니다. 아래 `ST0004`의 00:00 행은 00:00 이상 00:10 미만에 대여 1건과 반납 0건이 기록된 경우입니다.

![타슈 10분 실적의 파일 선택과 대여소 번호·시각·대여·반납 값](images/row.png)

[대전 자료 등록표](../../src/ai_backend/config/daejeon.toml)에서 이름과 파일 패턴을 확인하고, [월별 생성 코드](../../src/ai_backend/features/daejeon_monthly.py)에서 실제 결합 조건을 확인하세요.

[이전](README.md) · [시작 안내](README.md) · [다음](02-preprocessing.md)
