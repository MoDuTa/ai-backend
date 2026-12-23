# 대전 원본 정제 명령

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[대전 정제 순서](02-preprocessing.md) · [정제 게시 복구](../preprocessing.md) · [정답 정책과 모델 학습](training-reference.md)

## 대전 타슈 대여·반납 10분 집계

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

## 대전 타슈 모델 C 정답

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

## 대전 타슈 최근 대여·반납량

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

## 대전 타슈 평소 대여·반납량

새 대전 학습셋은 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`의 월별 Parquet와 `manifest.json`을 읽습니다. 각 이력 월의 말까지 V4로 빈 칸을 판정하고, 적용 월 전월 기준의 내부 ID로 과거 장소를 연결합니다. 이전 84일의 활동을 참조하는 V4 판정과 최대 56일의 평균 계산 기간을 구분합니다. 대전 전체 대여 공백은 제외합니다. 미확인 칸은 0으로 채우지 않습니다.

```powershell
$bike = Join-Path $drive 'regions/daejeon/processed/bike'
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v1"
uv run --locked python -m ai_backend.preprocessing.daejeon_profile_b --bike "$bike" --output "data/rental_profile_b_v2" --include-120m
```

새 출력 폴더에만 저장합니다. 10분은 `sample_count`, `estimated_zero_ratio_10min`을 사용하고 30분은 `sample_count_*`, `estimated_zero_ratio_*`에 `0_30`, `30_60`, `60_90`을 붙입니다. 평균과 표본 수·비율은 각각 선택할 수 있습니다.

`--include-120m`은 B v2를 생성합니다. 기존 열과 60~90분 통계를 보존하고 기준 시각 60분 후부터 120분 후 직전까지의 대여·반납·순유입 평균, 표본 수, 추정 0건 비율을 추가합니다. 같은 과거 날짜의 10분 칸 6개가 모두 유효해야 한 표본으로 셉니다. 2회 중 총 3칸을 추정했다면 비율은 3/12입니다. 표본이 없으면 표본 수는 0이고 나머지 네 값은 결측입니다.

공유할 때는 `regions/daejeon/processed/bike/features/rental_profile_b_v2/`에 월별 Parquet와 `manifest.json`을 함께 둡니다. 보유 데이터 목록에는 B v1과 v2가 별도로 표시됩니다. 월별 생성과 워크플로우에서는 v2를 사용합니다. 파일이나 필수 열이 없으면 평소 이용량 항목에 사유를 표시합니다. 이전 학습셋의 조회는 계속 지원합니다.

### 기존 기록 기반 A 재현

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

## 대전 타슈 대여소 기준정보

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

## 대전 타슈 월별 거리 이웃 (SD)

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

## 대전 타슈 월별 이동 이웃 (OD)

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

## 대전 타슈 활동 분포 분석

[분석 스크립트](../../scripts/daejeon_activity.py)는 학습 기간(2022-08~2025-06)의 10분 실적과 manifest를 읽습니다. 도시 전체 대여 공백이 일부라도 걸친 날짜는 제외합니다. 출력은 새 폴더를 지정합니다.

```powershell
uv run --locked python scripts/daejeon_activity.py `
    "$drive/regions/daejeon/processed/bike/rental_10min" `
    "data/daejeon/activity"
```

- `stations.csv`와 `station_hour.csv`는 대여소별 활동일·무기록 구간과 시간대별 거래 기록률입니다. `summary.csv`, `hourly.csv`, `gap_distribution.csv`, `active_days.csv`, `weekly.csv`에 그룹 요약과 분포를 저장합니다. `manifest.json`에 분석 기간·제외일·해시를 기록합니다.
- [해석 기준](../../daejeon.md#3단계-사전-분석-결과-2026-12-15)을 참고하세요. 기간 전체를 사용한 탐색용 통계이며 학습 피처나 0건 판정표에 직접 사용하지 않습니다.

## 대전 타슈 DC용 차등 0건 추정 실험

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

## 대전 타슈 DC용 시간별 이용량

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

## 대전 타슈 DC 이웃 비교 실험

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
- 비교용 산출물은 로컬에만 저장합니다. 이웃이 없는 경우와 거래가 0건인 경우를 구분합니다. 기준별 결과와 제약은 [대전 작업 기록](../../daejeon.md)에 있습니다.

## 대전 타슈 DC 11번과 19번 재검토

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

## 대전 타슈 19번 기준 월별 DC 매핑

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

## 대전 NASA SRTM 고도 정제

```powershell
uv run --locked python -m ai_backend.preprocessing.daejeon_srtm --drive-root "$drive"
```

`$drive`는 `bike-ai` 루트입니다. 대전은 `regions/daejeon/` 아래 `raw/terrain/srtm/SRTMGL1.003/N36E127.SRTMGL1.hgt.zip`과 `processed/bike/station_basics/monthly/monthly.parquet` 및 기준판 검증 기록을 사용합니다. 대여소 ID의 앞자리 0과 내부용 제외 표시를 유지합니다. 대전 월별 학습셋은 기준판과 검증 기록을 임시 폴더에 복사하고 학습셋 출처에 기록할 SHA-256과 대조합니다. 격자와 고도는 같은 사본으로 계산하고, 복사 중 판본이 달라지면 생성을 중단합니다. 각 기준월의 위치에 가장 가까운 표본을 골라 `elevation_m`에 저장하고, 같은 거리면 남쪽·동쪽 표본을 선택합니다. 좌표나 고도가 없는 경우 `elevation_status`에 사유를 남깁니다.

거래로 추정한 좌표는 다음 달 1일부터 적용합니다. 당시 원본 공개 시각은 확인되지 않았습니다. 동일한 결과는 재사용하고 입력 또는 결과가 달라지면 기존 파일을 덮어쓰지 않습니다. 대전 보유 데이터에서 원본과 정제본을 조회할 수 있습니다.

## 대전 ASOS 해면기압 정제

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

## 대전 초단기실황 시간별 정제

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
