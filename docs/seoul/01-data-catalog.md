# 01 · 서울 데이터 목록과 읽는 법

> **처음에는 공유 Drive에 있는 자료를 그대로 쓰면 됩니다.**
>
> - `raw`는 받은 원본이고 `processed`는 학습에 쓰기 좋게 정리한 자료입니다. 대여 이력은 이용량을 배우는 데, 정각 재고는 예측을 채점하는 데 씁니다.
> - 1월 1일 아침을 예측하려면 전년도 기록도 필요합니다. 1월 파일만 복사하면 과거 이용량이 빠집니다.

[시작 안내](README.md) ← **01** → [정제 규칙](02-preprocessing.md)

**처음 준비할 때는 이미 정제된 입력을 먼저 찾는다.** 2025년 실험에는 2024년 말 이력도 필요하다. 1월 1일 자정의 직전 10분은 전날 23:50부터다. 2025년 폴더만 골라 복사하면 월초 피처나 과거 평균이 끊긴다.

## 어디를 열어야 하나

[공유 Drive](https://drive.google.com/drive/folders/1tqFR4yVqzIp7RrRGCpyzcSGCxguBHKby)의 `bike-ai/`가 기준이다. 아래는 주요 경로다. 연월 표기는 실제 날짜로 바꾼다. `processed/bike/seoul`은 아래 표에서 `B`로 줄였다.

```text
bike-ai/
├── raw/                        제공 기관에서 받은 원본
│   ├── bike/seoul/             rental_history, inventory_hourly, station
│   ├── calendar/holiday/        연도별 JSON
│   ├── weather/                 observation, precipitation_type, asos
│   └── terrain/srtm/SRTMGL1.003/
├── processed/
│   ├── bike/seoul/
│   │   ├── station/             격자와 거치대 기준판
│   │   ├── rental_10min/        월별 실적
│   │   ├── inventory/           월별 정각 재고
│   │   ├── rental_status_10min/v1/
│   │   ├── station_elevation/srtm/
│   │   ├── mappings/            sd, od, dc
│   │   └── features/            rental_profile, 교통, 행사 등
│   └── weather/                 관측·강수형태·기압의 시간별 표
├── training_sets/               게시된 학습셋
└── models/                      게시된 모델과 실행 결과
```

`raw`는 재처리의 출발점, `processed`는 여러 실험이 재사용하는 표다. `features.parquet`은 선택한 열을 대여소와 예측 시각에 맞춰 모은 월별 문제지다. **보유 데이터에 이름이 보인다는 사실만으로 그 달에 사용할 수 있다고 판단하지 않는다.** [등록 설정](../../src/ai_backend/config/datasets.toml)과 [월별 판정](../../src/ai_backend/features/monthly_inputs.py)에서 실제 파일·필수 열·유효 기간을 확인한다.

## 기본 실험에 필요한 자료

기간은 2026-12-17까지의 [보관 기록](../../seoul.md)에 따른다. 월 파일이 있어도 일부 대여소와 시각이 비어 있을 수 있다. 공용 경로에서 새로 받은 파일의 기간과 해시는 별도로 확인한다.

| 출처와 확인 범위 | 원본 → 학습에 연결되는 파일 | 한 행과 용도 |
|---|---|---|
| [서울시 대여 이력 OA-15182](https://data.seoul.go.kr/dataList/OA-15182/A/1/datasetView.do) · 2022~2025 ZIP, 2026년 1~6월 CSV | `raw/bike/seoul/rental_history/` → `B/rental_10min/YYYY-MM.parquet` 48개월 | 원본 한 건에 출발·도착이 같이 있다. 집계 후 대여소와 10분 시작 시각당 대여·반납 건수다. P-F·T4·N-D와 정답에 쓴다. |
| [서울시 과거 재고 OA-22382](https://data.seoul.go.kr/dataList/OA-22382/F/1/datasetView.do) · 2022~2025 분기 ZIP 16개 | `raw/bike/seoul/inventory_hourly/` → `B/inventory/YYYY-MM.parquet` 48개월 | `station_no, observed_at_kst, stock_count`. 정각에 관측한 자전거 대수다. 0건 추정과 재고 평가에 쓴다. |
| [서울시 대여소 OA-13252](https://data.seoul.go.kr/dataList/OA-13252/F/1/datasetView.do) · 2021-06~2026-06 기준판 11개 | `raw/bike/seoul/station/` → `B/station/station_weather_grid_snapshots.csv`와 `station_capacity_snapshots.csv` | 기준판별 대여소와 게시일, 위치·격자·거치대 수. 29,833행, 고유 번호 3,031개다. 동시 운영 수와 다르다. |
| [기상청 초단기실황](https://data.kma.go.kr/data/rmt/rmtList.do?code=400&pgmNo=570) · 2022~2025 | `raw/weather/observation/` → `processed/weather/observation_hourly/weather_observations_YYYY.csv.gz` | 격자 `nx, ny`와 정각별 기온·1시간 강수량·습도·풍속. 대표 행정동의 명칭은 수집에만 사용한다. |
| 같은 출처의 강수형태 | `raw/weather/precipitation_type/` → `processed/weather/precipitation_type_hourly/precipitation_type_YYYY.csv.gz` | 동일 격자·시각의 강수형태 코드. 강수량과 분리되어 있다. |
| [기상청 ASOS](https://data.kma.go.kr/data/grnd/selectAsosRltmList.do) · 서울 108번, 2022-01-01 00시~2026-12-13 09시 | `raw/weather/asos/sea_level_pressure/YYYY/` → `processed/weather/sea_level_pressure_hourly/YYYY.parquet` | 도시 공통 시간별 해면기압(hPa)과 품질 상태. 2026년 12월은 일부만 보유했다. |
| [한국천문연구원 특일 정보](https://www.data.go.kr/data/15012690/openapi.do) · 2022~2027 | `raw/calendar/holiday/YYYY.json`을 직접 읽는다 | 공휴일에 해당하는 날짜, 이름, 대체공휴일 표시. 특일 전체를 휴일로 처리하지 않는다. |
| [NASA SRTMGL1 V003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003) · 대여소 기준판 11개 | `raw/terrain/srtm/SRTMGL1.003/` → `B/station_elevation/srtm/station_elevation.parquet` | 당시 대여소 좌표에 해당하는 해발 고도(m). 양쪽 `manifest.json`에서 제품·입력 해시를 확인한다. |

### 이미 계산해 둔 표와 생성 시 계산하는 값

| 표 | 파일과 범위 | 한 행을 읽는 방법 |
|---|---|---|
| 시간대별 과거 프로필 | `B/features/rental_profile/YYYY-MM.parquet` · 2022-02~2025-12 | 대여소 × 요일 × 10분 칸. C에서 출퇴근 순유입량으로 쓴다. P-F 두 열은 월 생성 때 별도 계산한다. |
| 0건 판정표 | `B/rental_status_10min/v1/YYYY-MM.parquet` · 2022~2025 | 대여소 × 10분 칸의 상태와 추정 근거. T02 실험용이다. 판정표 형식 v1과 학습 정답 경계 정책 v2는 서로 다른 버전이다. |
| 운영·수집 근거 | `B/features/station_operation_intervals.parquet`, `B/features/rental_collection_intervals.parquet` | 각각 운영과 수집이 확인된 구간. 기존 실험은 둘 다 없는 recorded 기준이었다. 실제 파일 유무를 먼저 본다. |
| 거리 SD | `B/mappings/sd/기준판월.parquet` · 학습 기간에 사용한 기준판 9개 | 대여소 한 곳과 거리로 고른 이웃 한 곳. 파일명과 실제 사용 시작일이 다르다. |
| 이동 OD | `B/mappings/od/적용월.parquet` · 2022-02~2025-12 | 대여소 쌍별 이동 수·순위·과거 기간. direction별 유입·유출을 합쳐 이웃을 고른다. |
| 상관 DC | `B/mappings/dc/적용월/neighbors.parquet`와 `manifest.json` · 47개월 | 대여·반납 방향별 이웃과 상관계수·공통 시간 수. 2022-01 선행 이력 없음, 2022-02 유효 연결 없음. |
| 최근 이용량 | 위 실적과 이웃을 월 생성 시 결합 | T4·N-D는 기존 별도 정제 방식의 `recent_usage` 파일을 요구하지 않는다. |

## 확장 후보와 운영용 데이터

| 자료 | 보관 기록·경로 | 선택 시 주의 |
|---|---|---|
| [서울 최근 7일 재고 OA-20447](https://data.seoul.go.kr/dataList/OA-20447/A/1/datasetView.do) | `raw/bike/seoul/inventory_recent/` → `B/inventory_recent/station_inventory_recent.parquet` | 수집 당시 336개 정각 기록. 14일 연속인지 확인해야 한다. |
| [서울 실시간 재고 OA-15493](https://data.seoul.go.kr/dataList/OA-15493/A/1/datasetView.do) · 실시간 거래 | 별도 `MoDuTa-Realtime/seoul/`와 [수집 코드](../../src/ai_backend/collection/) | 재고 증감에는 재배치도 섞인다. 거래 발생 시각과 최초 수신 시각을 구분한다. |
| [기상청 예보](https://www.data.go.kr/data/15084084/openapi.do) | `processed/weather/forecast_hourly/2026/` · 2026년 12월 일부 발표분 | 2025년 과거 예보 대용으로 쓸 수 없다. 예측 시각 이전의 발표본만 후보가 된다. |
| 서울 지하철·버스 | `raw/transit/seoul/metadata/`에 제공처별 기록. `B/features/station_transit_map/`, `transit_hourly/`, `station_transit_hourly/` | 연도 파일은 2022~2025. 버스 날짜별 시간 자료는 2023~2024 중심이다. 실제 56일 이력을 확인한다. |
| [문화행사 OA-23041](https://data.seoul.go.kr/dataList/OA-23041/S/1/datasetView.do) | `raw/event/seoul/history/` → `B/features/station_events/YYYY/` · 원본 19,794건, 2022~2025 매핑 | 일정이 당시 이미 공개됐는지는 미확인이다. 행사명은 모델에 그대로 들어가지 않는다. |
| [S-DoT OA-15964](https://data.seoul.go.kr/dataList/OA-15964/S/1/datasetView.do) | `raw/population/seoul/sdot/` → `processed/population/seoul/sdot/station_foot_traffic/YYYY-MM/` | 2022~2026 일부 날짜 누락. 공용 정제본과 공개 시차를 월별로 확인한 뒤 별도 실험한다. |

## 웹에서 실제 한 행 확인하기

1. 상단에서 **서울 → 데이터 목록·생성**을 열고 **목록 새로고침**을 누릅니다.
2. **보유 데이터 → 정제**에서 **10분 대여·반납 집계**를 선택합니다.
3. **데이터 상세**의 **예시 행을 읽을 파일**에서 해당 월을 고르고 **실제 한 행**을 확인합니다. 파일이 하나면 선택할 필요가 없습니다. 예시 한 줄은 열의 뜻을 확인하는 용도입니다. 한 달 전체가 온전한지는 월별 품질 검사에서 확인합니다.

![서울 10분 실적의 실제 한 행을 확인한 화면](images/row.png)

*화면에 보이는 1004번 대여소의 2025년 9월 1일 00시 첫 10분은 대여 0건, 반납 1건입니다. 예시 행은 파일 내용 확인용이며 첫 실습의 학습 월과는 다릅니다.*

`station_no`는 문자열로 보존한다. `bucket_start_kst=07:10`은 07:10부터 07:20 직전까지다. `rental_count=0, return_count=1`은 반납이 하나 발생한 기록이다. 표에 그 칸 자체가 없을 때의 판단은 [02](02-preprocessing.md)를 따른다.

**공유 제한** · 출처가 확인된 NASA 입력·파생값은 팀 공유가 가능하다. 기존 국토지리정보원 DEM 원본·파생값과 섞인 결과는 로컬 전용이다. `local_only` 표시를 바꾸거나 기존 파일의 이름만 변경해 게시하지 않는다.

---

[시작 안내](README.md) ← **01** → [정제 규칙](02-preprocessing.md)
