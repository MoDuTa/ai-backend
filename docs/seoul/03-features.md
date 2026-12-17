# 03 · 피처 사전과 실제 학습 행

> **피처는 모델이 예측할 때 보는 단서입니다.**
>
> - 한 행은 ‘102번 대여소, 오전 7시 10분’처럼 대여소 한 곳과 시각 하나를 뜻합니다. 그때 알 수 있는 날씨나 평소 이용량을 붙입니다.
> - 처음에는 기본 단서 22개를 쓰는 조합 C로 시작하세요. 조합 F는 최근 거래와 이웃 대여소 정보까지 65개를 씁니다.

[서울 학습 안내](README.md) · [정제 규칙](02-preprocessing.md) ← **03** → [학습셋 생성](04-dataset.md)

**조합 C의 입력은 22개, F는 65개**다. Parquet에는 예측 시각 `prediction_at_kst`와 기준판 이름 `snapshot_month`도 있어서 각각 24열·67열로 보인다. [입력 판정](../../src/ai_backend/training/model_c_data.py)에서 이 두 열은 제외한다. `station_no`는 결합 키이자 모델 입력이다.

## 예시 한 행부터 읽기

표의 예시는 **102번 대여소, 2025년 1월 1일 00:00 KST**다. Q03 검증용 F 파일을 직접 읽었고 소수는 반올림했다. 이때의 대여소 기준판은 `2024-06`이다.

- **시간** · 새해 첫날 수요일 0번 칸이다. 실황과 기압의 기준은 전날 23시다.
- **최근 실적** · 직전 10분은 기록이 없어 대여와 반납이 모두 NULL이다. 직전 30분은 한 칸이 기록돼 대여 1·반납 0이다. 60분은 두 칸에서 대여 2·반납 0이다. 이 세 구간은 겹치므로 더하지 않는다.
- **SD** · 가까운 10곳 중 직전 10분에 기록을 남긴 곳은 0곳이다. 직전 30분에는 4곳이 참여해 대여 1·반납 4였다.
- **OD** · 이동 이웃 10곳 중 직전 10분에 1곳이 참여해 대여 0·반납 1이었다. SD 대여 NULL과 OD 대여 0이 다른 이유다.

`string`은 문자열, `bool`은 참·거짓, `int`는 정수, `uint`는 음수가 없는 정수다. `float`와 `double`은 소수를 담는다. `10m`는 10분이다. 웹에서는 **사용 가능 입력**의 한글 이름을 선택한다. 표의 [선택 ID](../../src/ai_backend/config/datasets.toml)는 한 번에 선택되는 열을 구분하는 코드다.


## 조합 C · 기본 입력 22열

| # | 열 이름 | 선택 ID | 형식 | 한국어 의미 | 계산·결측 해석 | 예시 |
|---:|---|---|---|---|---|---:|
| 1 | `station_no` | 자동 | string | 대여소 번호 | 숫자 크기의 의미가 없는 식별자 | 102 |
| 2 | `nx` | 자동 | int32 | 기상 격자 X 번호 | 대여소 원래 위치의 동서 방향 격자 | 59 |
| 3 | `ny` | 자동 | int32 | 기상 격자 Y 번호 | 대여소 원래 위치의 남북 방향 격자 | 126 |
| 4 | `weekday` | 자동 | uint8 | 요일 번호 | 월 1 ~ 일 7 | 3 |
| 5 | `slot_10min` | 자동 | uint8 | 하루 중 10분 칸 | 시 × 6 + 분을 10으로 나눈 몫. 0~143 | 0 |
| 6 | `month_of_year` | `month` | uint8 | 월 | 1~12월 | 1 |
| 7 | `season` | `season` | uint8 | 계절 | 3~5월 1, 6~8월 2, 9~11월 3, 나머지 4 | 4 |
| 8 | `is_weekend` | `weekend` | bool | 주말 여부 | 토·일이면 참. 공휴일과 독립 | false |
| 9 | `rack_count` | `capacity` | int32 | 거치대 수(대) | 기준판의 수량. 미연결은 NULL | 15 |
| 10 | `srtm_elevation_m` | `srtm_elevation` | int16 | 해발 고도(m) | NASA 기준판·좌표·상태가 맞지 않으면 NULL | 12 |
| 11 | `commute_net_inflow` | `commute` | float | 출퇴근 순유입(대/10분) | 이전 56일, 양수면 유입 우세. 미연결은 NULL | 0 |
| 12 | `pf_avg_rental_10min` | `usual_pf` | float | 평소 10분 대여량(건) | P-F 가중평균. 표본 없으면 NULL | 0.7885 |
| 13 | `pf_avg_return_10min` | `usual_pf` | float | 평소 10분 반납량(건) | P-F 가중평균. 표본 없으면 NULL | 0.609 |
| 14 | `is_holiday` | `holidays` | bool | 공휴일 여부 | 특일 자료상 공휴일이면 참 | true |
| 15 | `holiday_name` | `holidays` | string | 공휴일 이름 | 복수 이름은 합친다. 일반일은 NULL | 1월1일 |
| 16 | `is_substitute_holiday` | `holidays` | bool | 대체공휴일 여부 | 휴일 이름에 ‘대체’가 있으면 참 | false |
| 17 | `sea_level_pressure_hpa` | `pressure` | double | 해면기압(hPa) | 서울 108번. 1시간 지연 후 직전 원본까지 허용 | 1022.6 |
| 18 | `temperature_c` | `weather` | float | 기온(°C) | 격자 실황. 음수도 가능 | 0.6 |
| 19 | `precipitation_1h_mm` | `weather` | float | 1시간 강수량(mm) | 관측된 0과 미관측을 구분 | 0 |
| 20 | `relative_humidity_pct` | `weather` | float | 상대습도(%) | 0~100 | 48 |
| 21 | `wind_speed_ms` | `weather` | float | 풍속(m/s) | 음수는 무효 | 0.6 |
| 22 | `precipitation_type` | `precipitation` | uint8 | 강수형태 코드 | 0 없음, 1 비, 2 비/눈, 3 눈. 4는 의미 확인 전 원코드 유지 | 0 |

## T4 · 자기 대여소 9열

| # | 열 이름 | 선택 ID | 형식 | 한국어 의미 | 계산·결측 해석 | 예시 |
|---:|---|---|---|---|---|---:|
| 23 | `recorded_rental_last_10m` | `recent_t4` | int64 | 직전 10분 대여 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | NULL |
| 24 | `recorded_return_last_10m` | `recent_t4` | int64 | 직전 10분 반납 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | NULL |
| 25 | `recorded_slots_10m` | `recent_t4` | uint8 | 직전 10분 거래 기록 칸 수 | 0~1칸. 거래 건수와 구분 | 0 |
| 26 | `recorded_rental_last_30m` | `recent_t4` | int64 | 직전 30분 대여 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | 1 |
| 27 | `recorded_return_last_30m` | `recent_t4` | int64 | 직전 30분 반납 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | 0 |
| 28 | `recorded_slots_30m` | `recent_t4` | uint8 | 직전 30분 거래 기록 칸 수 | 0~3칸. 거래 건수와 구분 | 1 |
| 29 | `recorded_rental_last_60m` | `recent_t4` | int64 | 직전 60분 대여 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | 2 |
| 30 | `recorded_return_last_60m` | `recent_t4` | int64 | 직전 60분 반납 합계(건) | 기록된 칸만 합산. 한 칸도 없으면 NULL | 0 |
| 31 | `recorded_slots_60m` | `recent_t4` | uint8 | 직전 60분 거래 기록 칸 수 | 0~6칸. 거래 건수와 구분 | 2 |

## SD · 거리로 선정한 이웃 10열

| # | 열 이름 | 선택 ID | 형식 | 한국어 의미 | 계산·결측 해석 | 예시 |
|---:|---|---|---|---|---|---:|
| 32 | `nd_sd_rental_sum_10m` | `nd_sd` | int64 | SD 직전 10분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | NULL |
| 33 | `nd_sd_rental_sum_30m` | `nd_sd` | int64 | SD 직전 30분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 1 |
| 34 | `nd_sd_rental_sum_60m` | `nd_sd` | int64 | SD 직전 60분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 6 |
| 35 | `nd_sd_return_sum_10m` | `nd_sd` | int64 | SD 직전 10분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | NULL |
| 36 | `nd_sd_return_sum_30m` | `nd_sd` | int64 | SD 직전 30분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 4 |
| 37 | `nd_sd_return_sum_60m` | `nd_sd` | int64 | SD 직전 60분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 8 |
| 38 | `nd_sd_active_neighbors_10m` | `nd_sd` | uint8 | SD 직전 10분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 0 |
| 39 | `nd_sd_active_neighbors_30m` | `nd_sd` | uint8 | SD 직전 30분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 4 |
| 40 | `nd_sd_active_neighbors_60m` | `nd_sd` | uint8 | SD 직전 60분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 9 |
| 41 | `nd_sd_mapped_neighbors` | `nd_sd` | uint8 | SD 이웃 총수(곳) | 0~10. 거래 유무와 무관 | 10 |

## OD · 이동 이력으로 선정한 이웃 10열

| # | 열 이름 | 선택 ID | 형식 | 한국어 의미 | 계산·결측 해석 | 예시 |
|---:|---|---|---|---|---|---:|
| 42 | `nd_od_rental_sum_10m` | `nd_od` | int64 | OD 직전 10분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 0 |
| 43 | `nd_od_rental_sum_30m` | `nd_od` | int64 | OD 직전 30분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 0 |
| 44 | `nd_od_rental_sum_60m` | `nd_od` | int64 | OD 직전 60분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 14 |
| 45 | `nd_od_return_sum_10m` | `nd_od` | int64 | OD 직전 10분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 1 |
| 46 | `nd_od_return_sum_30m` | `nd_od` | int64 | OD 직전 30분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 5 |
| 47 | `nd_od_return_sum_60m` | `nd_od` | int64 | OD 직전 60분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 11 |
| 48 | `nd_od_active_neighbors_10m` | `nd_od` | uint8 | OD 직전 10분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 1 |
| 49 | `nd_od_active_neighbors_30m` | `nd_od` | uint8 | OD 직전 30분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 4 |
| 50 | `nd_od_active_neighbors_60m` | `nd_od` | uint8 | OD 직전 60분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 10 |
| 51 | `nd_od_mapped_neighbors` | `nd_od` | uint8 | OD 이웃 총수(곳) | 0~10. 거래 유무와 무관 | 10 |

## DC · 수요 상관으로 선정한 이웃 14열

| # | 열 이름 | 선택 ID | 형식 | 한국어 의미 | 계산·결측 해석 | 예시 |
|---:|---|---|---|---|---|---:|
| 52 | `nd_dc_rental_sum_10m` | `nd_dc` | int64 | DC 직전 10분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 1 |
| 53 | `nd_dc_rental_sum_30m` | `nd_dc` | int64 | DC 직전 30분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 3 |
| 54 | `nd_dc_rental_sum_60m` | `nd_dc` | int64 | DC 직전 60분 대여 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 24 |
| 55 | `nd_dc_return_sum_10m` | `nd_dc` | int64 | DC 직전 10분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 3 |
| 56 | `nd_dc_return_sum_30m` | `nd_dc` | int64 | DC 직전 30분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 10 |
| 57 | `nd_dc_return_sum_60m` | `nd_dc` | int64 | DC 직전 60분 반납 합계(건) | 참여 이웃의 해당 방향 합계. 참여 0곳이면 NULL | 21 |
| 58 | `nd_dc_rental_active_neighbors_10m` | `nd_dc` | uint8 | DC 대여 직전 10분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 5 |
| 59 | `nd_dc_rental_active_neighbors_30m` | `nd_dc` | uint8 | DC 대여 직전 30분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 8 |
| 60 | `nd_dc_rental_active_neighbors_60m` | `nd_dc` | uint8 | DC 대여 직전 60분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 10 |
| 61 | `nd_dc_return_active_neighbors_10m` | `nd_dc` | uint8 | DC 반납 직전 10분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 4 |
| 62 | `nd_dc_return_active_neighbors_30m` | `nd_dc` | uint8 | DC 반납 직전 30분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 7 |
| 63 | `nd_dc_return_active_neighbors_60m` | `nd_dc` | uint8 | DC 반납 직전 60분 참여 수(곳) | 기록 있는 이웃만 셈. 없으면 0 | 10 |
| 64 | `nd_dc_rental_mapped_neighbors` | `nd_dc` | uint8 | DC 대여 이웃 총수(곳) | 0~10. 거래 유무와 무관 | 10 |
| 65 | `nd_dc_return_mapped_neighbors` | `nd_dc` | uint8 | DC 반납 이웃 총수(곳) | 0~10. 거래 유무와 무관 | 10 |

DC의 대여·반납 이웃은 서로 다를 수 있다. 기상 다섯 열은 모두 1시간 공개 지연과 [기상 보완 규칙](02-preprocessing.md)을 적용하며 보완 근거가 없으면 NULL이다. 격자 대체가 일어나도 `nx, ny`는 원래 대여소 격자를 유지한다.

## 추가 실험에서 만나는 열

| 선택 ID | 추가 열 | 해석·주의 |
|---|---|---|
| `subway` | `subway_avg_boardings`, `subway_avg_alightings` | 주변 역의 과거 같은 요일·시간대 평균 승차·하차 인원. 직전 56일 자료가 필요하다. |
| `bus` | `bus_avg_boardings`, `bus_avg_alightings` | 주변 버스 정류장 평균 승차·하차 인원. 기간을 확인한다. |
| `events` | `nearby_scheduled_event_count` | 주변 당일 예정 행사 수. 방문자 수는 알 수 없다. |
| `population_sdot` | `sdot_avg_visitors`, `sdot_observation_count` | 센서 기반 평소 유동인구와 근거 관측 수. 별도 정제본이 필요하다. |
| `usual_rentals`, `usual_returns` | 대여·반납 과거 평균 2열 | C0에서 P-F를 대체한다. |
| `rental10`~`return60` | 직전 거래 합계 6열 | D0의 기존 엄격한 집계. T4와 동시에 선택하지 않는다. |
| `sd`, `od`, `dc` | 기존 이웃 이용 합계 18열 | F0에서 N-D와 비교한다. 두 방식을 동시에 넣지 않는다. |

## 정답과 진단 열

`targets.parquet`에는 `target_rental_0_30`, `target_return_0_30`, `target_rental_30_60`, `target_return_30_60`, `target_rental_60_120`, `target_return_60_120`이 있다. 각 열은 그 구간의 건수다. `last_estimate_*`는 추정 0건의 마지막 시각을 검사하는 열이다. 모두 미래를 참고할 수 있어 피처에 넣지 않는다.

`recorded_slots_*`와 `*_active_neighbors_*`는 직전 기록만 요약한다. 현재 재고는 65개 피처 밖에서 예측 이용량을 재고로 바꿀 때 더한다. 미래 재고는 평가 때만 읽는다.

---

[서울 학습 안내](README.md) · [정제 규칙](02-preprocessing.md) ← **03** → [학습셋 생성](04-dataset.md)
