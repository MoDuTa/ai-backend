# 서울 원본 정제 명령

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[서울 정제 순서](02-preprocessing.md) · [정제 게시 복구](../preprocessing.md) · [월별 피처 계산](feature-reference.md)

## 서울 대여소 간 SD·OD 매핑

두 명령은 각각 `--output-dir` 아래 `sd/`, `od/`에 Parquet과 `manifest.json`을 만듭니다. 원본 ZIP을 로컬로 복사했다면 `--trips`에 로컬 원본 폴더나 ZIP 경로 여러 개를 지정할 수 있습니다.

```powershell
$stations = Join-Path $drive 'processed/bike/seoul/station/station_weather_grid_snapshots.csv'
$maps = Join-Path $drive 'processed/bike/seoul/mappings'
uv run --locked python -m ai_backend.preprocessing.station_neighbors sd `
    --stations "$stations" --output-dir "$maps" --from-month 2022-01 --to-month 2025-12
uv run --locked python -m ai_backend.preprocessing.station_neighbors od `
    --stations "$stations" --output-dir "$maps" --from-month 2022-01 --to-month 2025-12 `
    --trips "$drive/raw/bike/seoul/rental_history" --history-start 2022-01 --history-months 12
```

- **SD**는 예측일에 적용 가능한 최신 기준판 전체를 하나 선택합니다. `available_from`은 기준월 첫날과 게시 다음 날 중 늦은 날입니다. 좌표 변경이 월중이면 그날부터 새 매핑을 씁니다. 자기 자신을 제외하고 반경 2,000m 내 Haversine 거리순으로 최대 20곳을 보관합니다.
- **OD**는 적용 월 첫날의 기준판에 있는 대여소끼리만 연결합니다. `history_start`부터 `history_end`까지 대여하고 적용 월 시작 전에 반납한 서로 다른 대여소 간 이동을 사용합니다. 2022년 1월은 선행 이력이 없어 매핑을 생략하며 2월부터 최대 12개월까지 이력을 늘립니다. 적용 월의 첫날에 사용 가능한 자료인지 실제 수신 시차를 별도로 확인합니다.
- 한 행은 `station_no`에서 본 `neighbor_station_no` 한 곳입니다. OD는 `outbound_count + inbound_count = total_count`로 순위를 매깁니다. `movement_ratio`의 분모인 `station_total`은 순위 제한 전 전체 상대와의 이동 건수입니다. `median_duration_min`은 양방향 이동시간의 중앙값(분)입니다. 두 방식 모두 동률은 상대 대여소 번호 오름차순입니다.
- 기본 조합은 `is_default = true`로 선택합니다. SD는 1km 내 상위 10곳, OD는 이동량 상위 10곳입니다. 후보에서 `rank <= 5` 또는 `rank <= 20`을 지정하고 SD는 `distance_m` 조건을 함께 적용할 수 있습니다. 이웃이 없는 대여소는 매핑 행이 없으므로 학습 키를 기준으로 왼쪽 결합합니다.
- OD는 원본 SHA-256별로 `data/seoul_neighbors/cache/`에 대여 월별 이동 정보를 저장합니다. `--cache-dir`로 위치를 바꿀 수 있습니다. 원본이 빠지거나 같은 월이 중복되면 중단합니다. `--history-months`는 3·6·12·24 중 선택합니다. 실험 조건이나 생성 범위를 바꿀 때는 별도 출력 폴더를 사용합니다.

## 서울 수요 상관관계(DC) 기준 비교

기본 실행은 확인·추정 0건을 포함하고 두 대여소의 유효 시간이 **누적 720시간 이상**인 경우만 사용합니다. 신규 대여소도 같은 기준을 적용합니다. 공통 표본에서 어느 한쪽의 분산이 0이면 제외합니다. 이웃이 없는 대여소는 매핑 행이 없으므로 학습셋을 연결할 때 해당 DC 피처를 결측으로 유지합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.station_dc --drive-root "$drive" --apply-month 2025-01
```

공유 결과는 `processed/bike/seoul/mappings/dc/YYYY-MM/`에 있습니다. 새 적용 월을 공유 경로에 생성하려면 위 명령에 `--output-dir "$drive/processed/bike/seoul/mappings/dc"`를 추가합니다. 대시보드의 서울 **보유 데이터**에서 DC 매핑·산출용 시간별 이용량·월별 이웃 확보 현황을 각각 확인할 수 있습니다. 세 항목 모두 폴더의 **적용 월**을 표시합니다. 시간별 이용량은 인접한 적용 월끼리 이력이 겹치므로 분석할 적용 월의 파일만 읽습니다.

적용 월 첫날 00시(KST)보다 앞선 거래와 재고만 사용합니다. 예를 들어 2025년 1월에 적용할 이력은 2024년 1~12월입니다. 서울 거래량 비교에만 이력 시작 전 8주까지 추가로 참조합니다. 실제 수신 시각은 따로 검증해야 합니다. 이미 계산한 폴더는 보존하며 재실험은 `--output-dir`로 다른 상위 폴더를 지정합니다.

- `hourly.parquet`에는 적용 월 기준판의 각 대여소와 정각별 대여·반납 건수 및 10분 칸의 상태별 개수를 저장합니다. 미확인이 하나라도 있으면 해당 시간 합계는 NULL입니다. 앞뒤 4주를 참조하는 사후 판정표 v1은 읽지 않습니다. 서울 거래량을 직전 8주 같은 요일·시각과 비교하고, 대여소의 앞뒤 6시간 거래와 시간 양끝의 재고도 마감 전 자료로 제한합니다.
- `neighbors.parquet`은 대여와 반납(`direction`)별로 피어슨 상관계수가 0.5 이상인 이웃을 높은 순으로 최대 10곳 선정합니다. 자신은 제외합니다. 공통 유효 시간(`common_hours`)에서 해당 방향 거래가 1건 이상인 시간을 기준 대여소(`station_active_hours`), 상대 대여소(`neighbor_active_hours`), 양쪽 모두(`both_active_hours`), 한쪽 이상(`either_active_hours`)으로 나누어 기록합니다. 동시 0건 시간은 `both_zero_hours`, 공통 시간 중 그 비율은 `both_zero_ratio`(0~1)입니다. 이 지표들은 점검용이며 선정 순위에 영향을 주지 않습니다.
- `comparison.csv`는 이웃이 한 곳 이상인 대여소 수와 10곳을 채운 대여소 수, 총 연결 수를 보여줍니다. `manifest.json`에 마감 시각·선정 근거·기준판·파일 해시를 남깁니다. 실제 기록만 사용한 결과(`observed`) 및 0건 포함 결과(`with_zeros`)를 24·72·168·720시간별로 비교하려면 위 명령에 `--compare --output-dir data/seoul_dc/comparison`을 추가합니다. 이때 `is_default=true`가 기본 조합입니다. 생성 결과는 자동으로 학습에 적용되지 않습니다.

## 서울 NASA SRTM 고도 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.seoul_srtm --drive-root "$drive"
```

[SRTMGL1 V003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003)의 `N37E126.SRTMGL1.hgt.zip`과 `N37E127.SRTMGL1.hgt.zip`을 그대로 사용합니다. `processed/bike/seoul/station/station_weather_grid_snapshots.csv`의 기준월·대여소 번호별로 가장 가까운 표본의 고도(m)를 추출합니다. `available_from`은 기준월 첫날과 게시 다음 날 중 늦은 날짜입니다. 원본 결측(-32768), 잘못된 좌표, 범위 밖 좌표는 고도를 NULL로 두고 `elevation_status`로 구분합니다.

기존 결과와 내용이 다르면 덮어쓰지 않습니다. 새 기준판을 추가할 때는 별도 작업 폴더에 같은 입력 경로를 구성해 재생성하고 비교하세요.

서울 월별 학습셋이나 워크플로우에서 **NASA SRTM 대여소 고도 (m)** 를 선택하면 `srtm_elevation_m` 열을 추가합니다. 기본값은 선택 해제이며 CLI 피처 ID는 `srtm_elevation`입니다. 예측일에 유효한 기준월·적용 시작일·대여소 번호가 모두 일치하는 정제값만 사용합니다. 고도가 없는 대여소는 NULL로 두고, 해당 월에 유효한 값이 하나도 없으면 선택할 수 없습니다.

## 서울 ASOS 해면기압 정제

서울 108번 관측소의 CP949 원본을 관측 연도별로 보관합니다. 각 행의 키는 관측소 번호와 한국 시각 정각입니다. 서울과 대전은 아래의 같은 품질검사 규칙을 사용합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.asos_pressure --region seoul `
    "$drive/raw/weather/asos/sea_level_pressure" `
    --output-dir "$drive/processed/weather/sea_level_pressure_hourly" `
    --through-date 2026-12-13
```

2026년 12월 13일 원본은 09시까지입니다. 이날 10~23시는 `manifest.json`의 누락 시각에 기록됩니다. 보유 데이터에서 ‘서울 ASOS 시간별 해면기압 원본’과 ‘서울 시간별 해면기압’으로 확인할 수 있습니다.

서울 **데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 **서울 해면기압 (ASOS · 1시간 지연)** 을 선택하면 서울 108번 관측소의 `sea_level_pressure_hpa` 한 열을 모든 대여소에 공통으로 붙입니다. 격자 날씨와 독립적으로 선택할 수 있습니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features pressure
```

기압 관측값은 관측 1시간 뒤부터 다음 정각 전까지 사용한다고 가정합니다. 07:00~07:50 예측에는 06:00 관측값을, 08:00 예측에는 07:00 관측값을 사용합니다. 1월 1일 첫 한 시간은 전년도 12월 31일 23시를 참조합니다. 해당 정각에 유효한 값이 없으면 바로 한 시간 전의 원본을 확인하고, 이 값도 없으면 NULL로 둡니다. 실제 수신 시각은 원본에 없으므로 운영 전 수신 지연을 확인하세요.

학습셋 `manifest.json`의 `pressure_release`에 `hourly_lag`, 지연 시간 60분과 `previous_hour_v1`을 기록합니다. 기존 일별 기압 학습셋은 새 폴더에서 다시 생성하세요. Prefect는 기압 기준이 다르면 기존 결과를 재사용하지 않습니다.

## S-DoT 유동인구 피처

대상 월 시작 전에 공개된 센서 위치 기준판을 사용합니다. 그 공개일 다음 날 이후이면서 대상 월 시작 전 최대 56일의 관측 중, 등록 시각이 월 시작 전인 기록을 사용합니다. 주간 CSV의 공개일은 파일 기간 종료 후 8일로 추정합니다. 실제 파일별 공개일 확인 이력이 확보되면 이 기준을 재검토합니다. [서울시 S-DoT 유동인구 자료](https://data.seoul.go.kr/dataList/OA-15964/S/1/datasetView.do)

대여소 좌표 기준으로 기본 500m 안의 가장 가까운 센서를 고릅니다. 같은 요일·10분대의 평균 방문자 수와 집계에 사용한 관측 수를 저장합니다. 실제로 관측된 0은 보존하며 센서 연결 또는 관측 근거가 없으면 학습 피처는 `NULL`입니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.sdot --drive-root "$drive" --month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-12 --features population_sdot
```

첫 명령은 공유 Drive의 정제 경로에 월별 결과를 게시합니다. 로컬에 먼저 저장하려면 `--output-dir data/sdot`를 추가합니다. 별도 위치 기준판이 있으면 공개일을 확인한 뒤 `--locations-file`과 `--locations-published`를 지정합니다. 월 시작 전에 공개된 기준판이 확보된 월부터 처리할 수 있습니다.

워크플로우는 S-DoT 산출물과 공유 Drive에 있는 원본의 체크섬을 확인합니다. 정제 옵션을 켜면 파일이 누락됐거나 Drive 원본이 달라진 월을 다시 만듭니다. 기존 산출물에 체크섬 기록이나 Drive 내 기준판의 공개일이 빠진 경우에도 다시 정제합니다.

공유 Drive 밖의 `--locations-file`은 파일 체크섬 기록과 자동 변경 감지 대상에서 제외합니다. 외부 파일의 내용이 바뀌어도 기존 S-DoT 결과가 재사용될 수 있습니다. 외부 기준판을 바꿨거나 해당 월의 결과를 복구해야 하면 실제 파일 경로와 공개일로 `--locations-file`, `--locations-published`, `--refresh`를 지정해 직접 다시 정제합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.sdot --drive-root "$drive" --month 2025-12 `
  --locations-file "C:\data\sdot\locations.xlsx" --locations-published 2025-10-01 --refresh
```

월별 학습셋 생성은 갱신이 진행 중이거나 피처 파일의 체크섬이 정제 기록과 다르면 중단됩니다. S-DoT가 바뀐 경우 기존 학습셋의 버전은 보존되며, 새 입력으로 학습하려면 새 학습셋 출력 경로를 사용합니다.

## 연말 반납 보정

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

## 정각 재고 정제 예시

PowerShell에서 `$drive`에 공유 Drive의 `bike-ai` 경로를 지정한 뒤 실행합니다. 분기 ZIP 하나를 입력해 해당 기간만 처리할 수도 있습니다.

```powershell
uv run python -m ai_backend.preprocessing.inventory_hourly "$drive/raw/bike/seoul/inventory_hourly/2022" --year 2022 --output-dir "$drive/processed/bike/seoul/inventory"
```

출력은 `station_no`, `observed_at_kst`, `stock_count`를 담습니다. 같은 대여소·시각의 값이 같으면 한 행으로 합치고, 값이 충돌하는 키는 로그에 표시하고 제외합니다. 관측된 0대는 그대로 보존합니다. 기존 월 파일을 교체할 때는 `--overwrite`를 사용합니다.

## 최근 7일 재고 API 응답 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.inventory_recent `
  "$drive/raw/bike/seoul/inventory_recent" `
  --output-dir "$drive/processed/bike/seoul/inventory_recent"
```

압축 JSON 페이지와 7일 CSV에 기록된 관측을 합쳐 `station_no`, `observed_at_kst`, `stock_count` 세 열을 Parquet과 CSV로 저장합니다. **서울 → 보유 데이터 → 따릉이 시간별 재고 API 통합본**에서 두 형식과 실제 관측 구간을 확인할 수 있습니다. 중간에 수집하지 않은 시간은 비워 둡니다. 대여소 번호는 API 응답의 대여소명 앞에서 가져옵니다. 동일한 관측의 중복은 한 행으로 합치고, 값이 충돌하면 저장을 중단합니다. 입력을 갱신해 기존 결과를 교체하려면 `--overwrite`를 사용합니다. `observed_at_kst`는 재고 관측 시각입니다. 과거 학습 피처로 사용할 때는 예측 시각에 해당 재고를 확인할 수 있었는지 확인합니다.

## 서울 10분 이용량과 0건 판정

공유 Drive의 `bike-ai`를 `$drive`로 지정합니다. 한 달만 만들려면 `--to-month`를 생략합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_status `
  --drive-root "$drive" `
  --from-month 2022-01 `
  --to-month 2025-12
```

월별로 `processed/bike/seoul/rental_status_10min/v1/YYYY-MM.parquet`을 생성합니다. 기존 월이 있으면 중단하므로 이어서 처리할 때는 첫 미완료 월부터 시작합니다. 같은 월을 교체하려는 경우에만 `--overwrite`를 사용합니다. 대시보드를 재시작한 뒤 **서울 → 보유 데이터 → 서울 10분 이용량과 0건 판정 (사후 분석용)** 에서 확인합니다.

당월 대여·반납 집계와 정각 재고, 대여소 기준판이 필요합니다. 게시 다음 날부터 적용되는 기준판의 대여소마다 하루 144칸을 생성합니다. `station_no`와 `bucket_start_kst`가 키이며 한 칸은 시작 시각부터 10분간입니다. 아래 순서로 판정합니다.

| `usage_status` | 조건 | `experiment_rental_count` / `experiment_return_count` |
| --- | --- | --- |
| `observed` | 10분 집계에 행이 있음 | 기록된 대여·반납 건수 |
| `confirmed_zero` | 운영과 수집 근거가 모두 10분 전체를 포함하는 빈 칸 | 0 / 0 |
| `estimated_zero` | 사후 추정 조건을 모두 충족하는 나머지 빈 칸 | 0 / 0 |
| `unknown` | 그 밖의 빈 칸 | NULL / NULL |

- `inventory_pair`와 `net_matches`는 해당 시간의 양쪽 정각에 재고가 있고 재고 변화가 기록된 반납량에서 대여량을 뺀 값과 일치하는지 나타냅니다. 재고 0대도 관측입니다.
- `city_hour_ok`는 한 시간의 여섯 칸에서 서울 전체 대여량과 반납량이 각각 양수이며 앞뒤 4주 같은 요일·시각 중앙값의 10% 이상일 때 참입니다. `station_bracketed`는 같은 대여소의 앞뒤 각각 6시간 안에 거래 기록이 있을 때 참입니다.
- 전월·다음 월의 집계와 다음 달 첫 정각 재고를 경계에서 참조합니다. 인접 월 파일이 없으면 확보된 주만 비교하며 없는 재고나 거래를 만들어 쓰지 않습니다. `processed/bike/seoul/features/`에서 아래 형식의 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`을 찾습니다. 하나라도 없으면 확인된 0건을 생성하지 않습니다. 입력 해시, 누락 파일, 판정 조건과 상태별 건수는 Parquet 메타데이터의 `rental_status`에 남습니다.

이 표는 이후 관측을 사용하므로 예측 시각의 피처로 연결하지 않습니다. 표에서 추정 0건을 제외할 때는 `usage_status IN ('observed', 'confirmed_zero')`로 제한합니다. 기존 10분 집계와 직전·평소 이용량은 그대로 유지합니다. [월별 학습셋 생성](../training/datasets.md#월별-학습셋-생성)에서 선택한 경우에만 모델 C 정답에 사용합니다.
