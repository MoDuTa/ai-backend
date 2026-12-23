# 서울 월별 피처 계산과 입력 조건

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[서울 피처 선택](03-features.md) · [정제 명령](preprocessing-cli.md) · [월별 생성](../training/datasets.md)

## 평소 이용량

**평소 대여량·평소 반납량·출퇴근 순유입량**은 서울의 월별 정제본을 만든 후 각각 선택합니다. 파일명은 피처를 적용할 월입니다. 해당 월 1일 00시(KST) 직전 최대 56일만 집계하고 월 안에서는 값을 고정합니다. 2022년 1월부터 자료가 있으면 2월은 1월 자료만, 3월부터는 56일을 사용합니다.

| 선택 항목 | 계산 방법 |
| --- | --- |
| 평소 대여량 · `avg_rental_10min` | 같은 대여소·요일·10분 구간의 관측 대여량 평균입니다. 월요일 07:10에는 과거 월요일 07:10 이상 07:20 미만을 사용합니다. |
| 평소 반납량 · `avg_return_10min` | 같은 조건의 관측 반납량 평균입니다. |
| 출퇴근 순유입량 · `commute_net_inflow` | 월~금 같은 요일의 07~09시와 17~19시를 따로 집계합니다. 해당 시간대의 반납 합계에서 대여 합계를 빼고 관측된 10분 구간 수로 나눕니다. 공휴일도 요일 기준이며 관측이 있는 출퇴근 외 구간은 0입니다. |

대여소·요일·10분 구간에 과거 표본이 없으면 세 값 모두 결측입니다. 정제본의 `sample_count`는 해당 10분 구간의 표본 수입니다. 운영·수집 근거가 둘 다 있으면 확인된 구간만 사용하고 그 안의 빈 칸은 0건으로 처리합니다. 근거가 없으면 기록된 구간만 사용하므로 저이용 대여소의 평균이 높게 추정될 수 있습니다. 근거 추가 또는 과거 집계 수정 후에는 영향을 받는 적용 월을 `--overwrite`로 다시 정제합니다. 입력 경로·체크섬, 기간과 집계 기준은 Parquet 메타데이터와 학습셋 manifest의 `rental_profile`에 기록됩니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_profile --drive-root "$drive" --from-month 2022-02 --to-month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --features month season weekend capacity usual_rentals usual_returns commute
```

**서울 P-F · 평소 10분 대여·반납량 (8·16주 가중평균)** (`usual_pf`)

**데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 P-F를 체크하면 [P-F 정제 모듈](../../src/ai_backend/preprocessing/rental_profile_pf.py)이 월별 생성 중 `pf_avg_rental_10min`과 `pf_avg_return_10min`을 계산합니다. 두 값은 해당 시각부터 10분간의 평소 이용 건수입니다. 기존 평소 대여량·반납량, 출퇴근 순유입량, T4와 독립적으로 선택합니다. 기본값은 해제입니다.

- 입력은 `processed/bike/seoul/rental_10min/YYYY-MM.parquet`의 적용 월 시작 전 최대 112일입니다. 별도 정제본을 미리 생성할 필요가 없습니다. 최초 보유 월부터 전월까지 연속된 파일이 필요합니다. 과거 거래가 없는 최초 월에는 선택할 수 없습니다.
- 월요일 08:10은 최근 8주 월요일 08:10의 대여·반납 기록에 월~금 08:00·08:10·08:20 기록을 보완합니다. 중복을 뺀 추가 기록이 3칸 미만이면 추가 표본 범위를 16주로 넓힙니다. 토·일은 주말끼리 계산하며 자정을 넘기지 않습니다.
- 동일 요일·시각의 합계와 표본 수를 S, n으로 두고 추가 표본의 평균을 B, 가중치를 k = min(추가 표본 수, 3)으로 둡니다. 두 방향별 평균은 (S + k × B) / (n + k)입니다. 추가 표본만 있으면 B를 쓰고 두 표본 모두 없으면 NULL입니다. 대여·반납 중 한쪽만 거래가 있어도 한 칸으로 셉니다. 양쪽 모두 0인 칸과 정답용 추정 0건은 제외합니다.
- `manifest.json`의 `usual_pf`에 이력 범위와 기준이 남고 `source_versions`에 입력 파일별 체크섬이 남습니다. 아래 명령은 P-F와 T4를 함께 사용합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features usual_pf recent_t4
```

## 직전 이용량

**직전 이용량 6개**는 서울의 10분 집계만으로 정제할 수 있습니다. 데이터 목록·생성 화면에서 기간과 대여·반납 방향별로 각각 선택합니다. Prefect 워크플로우에서 누락 자료 정제를 켜면 선택 월의 직전 이용량 파일이 없을 때 생성합니다.

| 08:30 예측 시 집계 구간(KST, 종료 시각 제외) | 대여량 | 반납량 |
| --- | --- | --- |
| 08:20~08:30 | `rental_last_10m` | `return_last_10m` |
| 08:00~08:30 | `rental_last_30m` | `return_last_30m` |
| 07:30~08:30 | `rental_last_60m` | `return_last_60m` |

각 구간에 필요한 1·3·6칸이 모두 관측돼야 합계를 계산합니다. 정답 생성과 동일하게 운영·수집이 둘 다 확인된 빈 칸만 0건입니다. 직전 10분이 미확인이면 정제본은 해당 행을 생략하고, 학습셋에는 시각을 유지하며 최근 이용량을 결측으로 둡니다. 월초는 전월 마지막 한 시간을 이어 읽습니다. 전월 파일이 없다면 당월 관측이 충분해진 시각부터 값을 제공합니다. 원본 집계나 근거가 갱신되면 해당 월과 영향을 받는 다음 달을 `--overwrite`로 다시 정제합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.recent_usage --drive-root "$drive" --from-month 2022-01 --to-month 2025-12
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2024-05 --features rental10 return10 rental30 return30 rental60 return60
```

과거 학습은 10분 구간이 끝나는 즉시 해당 실적을 사용할 수 있다고 가정합니다. 실제 예측에서 이 피처를 쓰려면 대여·반납 이벤트의 수신 지연과 수집 완료 여부를 확인해야 합니다. 실시간 연동 전에 운영할 모델은 해당 항목을 해제하고 학습합니다.

**서울 T4 · 기록된 이용량과 거래 발생 구간 수** (`recent_t4`)

**데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 T4 한 항목을 선택하면 [T4 정제 코드](../../src/ai_backend/preprocessing/recent_usage_t4.py)가 월별 생성 중 9개 열을 계산합니다. 전월 마지막 1시간과 당월 `rental_10min`에서 직접 읽으므로 별도의 `recent_usage` 생성 명령이 필요하지 않습니다. 전월 파일이 없으면 당월 기록만 사용하고 `manifest.json`의 `recent_t4.previous_month_available`에 false를 기록합니다.

| 08:00 예측 시 구간(KST, 끝 제외) | 기록된 대여 합계 | 기록된 반납 합계 | 거래가 발생한 10분 칸 수 |
| --- | --- | --- | --- |
| 07:50~08:00 | `recorded_rental_last_10m` | `recorded_return_last_10m` | `recorded_slots_10m` (0~1) |
| 07:30~08:00 | `recorded_rental_last_30m` | `recorded_return_last_30m` | `recorded_slots_30m` (0~3) |
| 07:00~08:00 | `recorded_rental_last_60m` | `recorded_return_last_60m` | `recorded_slots_60m` (0~6) |

대여나 반납이 한 건이라도 있으면 한 칸입니다. 반납 2건만 기록된 한 칸이 전부라면 대여 0, 반납 2, 칸 수 1입니다. 거래 기록이 전혀 없으면 두 합계는 NULL, 칸 수는 0입니다. 수집 누락 여부는 이 수치만으로 판단할 수 없습니다. 정답의 추정 0건 옵션과 독립적이며 기존 직전 이용량 및 SD·OD·DC의 계산 규칙을 유지합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features recent_t4
```

## 이웃 대여소 이용량

**서울 N-D · 이웃 이용량과 참여·매핑 수**

대시보드를 재시작하고 **데이터 목록·생성 → 사용 가능 입력** 또는 **워크플로우 실행 → 추가 피처**에서 N-D 항목을 선택합니다. [N-D 정제 모듈](../../src/ai_backend/preprocessing/neighbor_usage_nd.py)이 월별 생성 시 기존 매핑과 `processed/bike/seoul/rental_10min/`의 전월 말·당월 실적을 결합합니다. 별도로 이웃 이용량 파일을 만들거나 자기 대여소 T4를 선택할 필요가 없습니다. 전월 파일이 없으면 월초 첫 1시간은 당월 기록만 사용합니다.

| 선택 ID | 이웃 목록 | 대여·반납 합계 | 참여 이웃 수 | 전체 매핑 수 | 추가 열 |
| --- | --- | ---: | ---: | ---: | ---: |
| `nd_sd` | 예측일 기준 가까운 대여소 | 6 | 3 | 1 | 10 |
| `nd_od` | 월별 이동량 상위 대여소 | 6 | 3 | 1 | 10 |
| `nd_dc` | 월별 수요 상관 이웃, 대여·반납 각각 선정 | 6 | 6 | 2 | 14 |

예를 들어 08:00의 `nd_sd_rental_sum_30m`은 07:30 이상 08:00 미만에 기록된 SD 이웃의 대여 건수를 더합니다. 이 시간에 대여 또는 반납이 한 번이라도 기록된 곳은 `nd_sd_active_neighbors_30m`에 한 곳으로 셉니다. `nd_sd_mapped_neighbors`는 거래와 무관하게 선정된 전체 이웃 수입니다. DC의 참여 수는 각 방향의 이웃 목록 안에서 같은 기준으로 셉니다.

| 상황 | 전체 매핑 수 | 참여 수 | 대여 합계 |
| --- | ---: | ---: | ---: |
| 매핑 없음 | 0 | 0 | NULL |
| 이웃 5곳 모두 기록 없음 | 5 | 0 | NULL |
| 5곳 중 2곳에서 반납만 기록 | 5 | 2 | 0 |

미기록 칸에 추정 0건을 넣지 않습니다. 기존 `sd`·`od`·`dc`와 함께 선택해도 열 이름이 구분됩니다. `manifest.json`의 `neighbor_nd`에서 선택 방식·월초 이력 여부를, `quality.json`의 `neighbor_coverage`에서 합계별 전체 매핑 수와 참여 수의 월간 합을 확인합니다.

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features nd_sd nd_od nd_dc
```

**서울 기존 이웃 이용량 18개**는 같은 화면에서 방식별로 선택합니다. 각 방식은 직전 10·30·60분의 대여량·반납량 합계 6개를 추가합니다. 대여소 자체의 직전 이용량을 따로 선택할 필요는 없습니다.

| 선택 ID | 이웃 선정 방식 | 입력 파일 (`processed/bike/seoul/` 기준) |
| --- | --- | --- |
| `sd` | 예측일에 적용 중인 기준판에서 1km 내 가까운 10곳까지. 월중 변경도 반영 | `mappings/sd/{기준판 월}.parquet` |
| `od` | 월초에 확정한 양방향 이동량 상위 10곳까지 | `mappings/od/{적용 월}.parquet` |
| `dc` | 월초에 확정한 방향별 상관관계 상위 10곳까지. 대여 이웃은 대여량에, 반납 이웃은 반납량에 사용 | `mappings/dc/{적용 월}/neighbors.parquet`과 월별 `manifest.json` |

```powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --month 2025-01 --features sd od dc
```

[이웃 이용량 계산](../../src/ai_backend/features/neighbor_usage.py)은 기본 매핑(`is_default`)과 `features/recent_usage/{적용 월}.parquet`의 같은 예측 시각을 결합합니다. 예를 들어 08:30의 `sd_rental_sum_30m`은 거리 이웃 중 08:00 이상 08:30 미만의 세 칸이 모두 관측된 대여소의 대여 건수를 더합니다. 관측된 0건은 유지합니다. 이웃이 없거나 해당 구간을 관측한 곳이 하나도 없으면 `NULL`입니다. 60분은 연속 6칸이 필요해 결측률이 높을 수 있습니다. DC 매핑용 추정 0건과 정답의 추정 0건 설정은 직전 이용량에 사용하지 않습니다.

월별 `features.parquet`에 선택한 열만 저장합니다. `quality.json`의 `feature_missing`은 결측률, `neighbor_coverage`는 피처별 전체 합산 대상 수와 실제 관측 수를 보여줍니다. 두 수의 단위는 월간 이웃 연결 × 예측 시각입니다. 현재 공유 자료 기준 2022년 1월은 OD·DC 선행 이력이 없으며 2월 DC는 빈 매핑이라 6개 값이 모두 결측입니다.

대여소 기준판은 기준월 시작일과 게시 다음 날 중 늦은 날부터 사용합니다. 시간별 실황은 1시간 뒤부터 입력으로 사용합니다. 교통 피처는 선택한 월 시작 직전 56일의 같은 요일·시간대 평균입니다. 행사 피처는 행사일이 확인된 주변 일정의 당일 개수를 집계합니다. 일정 보관본은 당시 공개 시점 이력이 없어, 행사 피처를 사용한 평가에는 그 제약이 있습니다.

서울에서 **격자 날씨 실황**, **강수형태**, **서울 해면기압**을 선택하면 [정제 코드](../../src/ai_backend/preprocessing/seoul_weather.py)가 월별 생성 중 자동으로 적용됩니다. 별도 실행이나 Drive 입력 파일 변경은 필요 없습니다. 07:40 예측에는 06시 관측을 사용하며, 직전 실황은 05시 원본 한 번만 허용합니다. 월초 첫 예측을 위해 전월 말 22시부터 읽습니다.

## 기상과 해면기압

| 항목 | 결측일 때 첫 후보 | 다음 후보 |
| --- | --- | --- |
| 기온·1시간 강수량 | 같은 시각 상하좌우 유효값의 중앙값 | 같은 격자의 직전 실황 |
| 강수형태 | 같은 시각 상하좌우 최빈 코드. 동률이면 작은 코드 | 같은 격자의 직전 실황 |
| 습도·풍속 | 같은 격자의 직전 실황 | 같은 시각 상하좌우 유효값의 중앙값 |
| 서울 해면기압 | 서울 108번 관측소의 직전 유효 정각 값(최대 1시간 전) | 없음 |

유효한 0은 유지합니다. 기온 −40~50°C, 강수량 0~200mm, 습도 0~100%, 풍속 0~60m/s, 강수형태 정수 0~4를 이번 서울 자료의 검사 범위로 사용합니다. 32개 격자가 동시에 −1°C이고 나머지 실황 3개 열이 모두 비면 기온도 결측으로 봅니다. 단독 −1°C와 검토 중인 코드 4는 유지합니다. 대체 후보가 없으면 NULL입니다. 보완한 값은 다른 결측의 입력으로 쓰지 않습니다.

북부 미수집 (59,129)는 (59,128)을, (60,129)는 (60,128)과 (61,129) 중 대여소 좌표에 가까운 격자를 사용합니다. 원래 격자에서 빠진 항목에 한해 고정 후보의 동시각 원본, 직전 정각 원본 순으로 확인합니다. 좌표가 없거나 원래 격자와 일치하지 않으면 고정 후보를 적용하지 않습니다.

기존 학습 열과 `nx`·`ny`는 유지합니다. `manifest.json`의 `weather_fallback.hourly`에는 격자별 보완 시각·항목·방법·출처와 범위 검사 건수가, `stations`에는 북부 고정 후보와 열별 보완 시간 수가 남습니다. `pressure_previous_hours`는 직전 기압을 사용한 대상 관측 시각입니다. 시각은 KST입니다. 기존 파일에는 소급 적용되지 않으므로 이전 결과를 보존하고 새 출력 폴더에 다시 생성하세요. Prefect는 정책이 다른 기존 학습셋을 재사용하지 않습니다.

월별 정답은 0~30분, 30~60분마다 10분 실적 3칸을 합산하고 60~120분은 연속 6칸을 합산합니다. 공유 Drive의 `processed/bike/seoul/features/`에 `station_operation_intervals.parquet`과 `rental_collection_intervals.parquet`이 모두 있으면 [운영·수집 구간](../training/datasets.md#10분-이용량과-학습-정답)과 10분 집계 월 파일을 사용합니다. 두 근거로 확인된 빈 구간은 0건으로 채우고 미확인 구간은 결측으로 둡니다. 근거 파일이 빠져 있으면 집계에 실제로 기록된 구간만 사용합니다. 다음 달 집계 파일이 있으면 말일의 정답을 만들 때 다음 달 첫 50분(최대 120분 설정은 110분)까지 확인합니다. 기존 월별 학습셋을 다시 만들려면 다른 출력 폴더를 지정합니다.
