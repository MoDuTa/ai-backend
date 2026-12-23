# 데이터 정제와 게시 복구

[저장소 소개](../README.md) · [실행 명령](cli.md)

[수집과 누락 확인](collection.md) · [서울 정제 명령](seoul/preprocessing-cli.md) · [대전 정제 명령](daejeon/preprocessing-cli.md) · [월별 학습셋](training/datasets.md)

## 데이터 정제 스크립트

아래 입출력 경로는 공유 Google Drive의 `bike-ai/`를 기준으로 합니다. 각 스크립트는 프로젝트 루트에서 `uv run python -m ai_backend.preprocessing.<모듈명> --help`로 실행 옵션을 확인할 수 있습니다. 로컬 처리에는 Git에서 제외되는 `data/`를 사용할 수 있습니다.

### 중단된 정제 게시 복구

여러 파일을 함께 게시하다 멈추면 **처음과 같은 파일 목록으로 정제를 재실행**할 수 있습니다. 정제 원본 없이 교체 전 결과만 복원하려면 아래 절차를 사용합니다. 복구하면 중단된 게시에서 새로 만든 파일과 남은 교체 대기본이 제거됩니다. 이미 완료한 게시에는 적용되지 않습니다.

1. 다른 PC에서도 해당 출력 폴더에 쓰는 정제 작업을 멈추고 Drive 동기화가 끝났는지 확인합니다. `$output`은 `.publication-pending`이 들어 있는 출력 폴더입니다. 아래 명령으로 복구 범위를 먼저 확인합니다.

   ```powershell
   $output = Join-Path $drive 'processed\bike\seoul\rental_10min'
   uv run --locked python -m ai_backend.preprocessing.publication --inspect "$output"
   ```

2. 출력 경로와 복원·제거할 월별 파일이 의도한 작업에 해당하는지 확인합니다. 복구할 기록이 없으면 여기서 마칩니다. 게시 기록 없이 임시 폴더만 남았다면 정리해도 되는지 확인합니다. 목록 확인만으로 백업 검사가 완료되지는 않습니다.
3. **같은 PC와 경로에서** 마지막 줄의 `--expect` 뒤에 표시된 64자리 확인값만 입력합니다. 이전의 `--recover` 단독 명령은 더 이상 실행되지 않습니다.

   ```powershell
   $expected = Read-Host '확인한 게시의 64자리 확인값'
   uv run --locked python -m ai_backend.preprocessing.publication --recover "$output" --expect "$expected"
   ```

4. 복구 명령은 게시 잠금을 잡고 경로·임시 폴더와 기록 파일의 식별 정보·기록 내용을 다시 대조합니다. 불일치하면 아무 파일도 되돌리지 않습니다. `--inspect`부터 다시 시작해 변경된 목록을 검토하세요. 새 확인값을 자동으로 받아 재시도하지 마세요.
5. 복구 성공 후 `--inspect`에서 남은 게시가 없고 원래 월별 파일이 복원됐는지 확인합니다. 필요한 월만 다시 정제하고, 동기화 후 학습셋 생성을 재개합니다. `--overwrite`로 미완료 게시 검사를 건너뛸 수 없습니다.

### 정제기 버전을 바꾸기 전후의 복구

버전 전환 전에 게시 작업을 멈추고 각 출력 폴더의 `.publication-pending` 유무를 확인합니다. 미완료 기록이 있으면 먼저 복구합니다. 실패 시 출력 폴더 전체를 숨김 폴더와 함께 별도 작업 위치에 보존하세요. `changes.json`을 수동 편집하거나 `old/`와 `ready/`를 삭제하면 복구 근거가 사라집니다.

| 상황 | 처리 방법 |
| --- | --- |
| 구버전에서 게시 중단 후 업데이트 | 구버전은 기존 파일을 `true`, 새 파일을 `false`로 기록합니다. 기존 파일의 백업이 있거나, 교체 전 파일과 `ready/`의 대기본이 둘 다 남아 있으면 신버전으로 복구할 수 있습니다. 신버전은 첫 복원 전에 이전 판본의 SHA-256을 기록합니다. |
| 구버전이 일부 백업을 원위치에 옮긴 뒤 중단 | `true`인 파일에 백업과 대기본이 모두 없으면 정상 복원과 백업 유실을 구별할 수 없습니다. 원위치 파일이 있더라도 자동 복구를 중단합니다. **구버전으로 강제 재실행하지 마세요.** Drive 버전 기록이나 별도 백업에서 게시 직전 판본을 확인한 뒤, 검증한 원본을 해당 출력 폴더의 `.publication-pending/old/<상대 경로>`에 복사하고 다시 조회·복구합니다. 원본을 확인할 수 없다면 기존 폴더를 보존하고 별도 출력 폴더에 같은 입력과 설정으로 전체 대상 파일을 재생성해 검증합니다. |
| 신버전에서 게시나 복구 중단 후 구버전으로 복귀 | 기존 파일의 SHA-256 문자열이 든 기록은 구버전이 읽지 못합니다. 이미 버전을 되돌렸다면 해당 기록을 지원하는 신버전에서 먼저 조회·복구하고 미완료 기록이 사라진 뒤 구버전을 다시 사용합니다. 해시를 불리언으로 바꾸지 마세요. |

신버전은 기존 파일의 백업 또는 원위치 파일이 기록된 SHA-256과 일치하는지 전체 검사한 뒤 복원합니다. 한 파일이라도 판본을 확인할 수 없으면 남은 백업을 유지합니다. 특히 대전 기준판 게시가 미완료인 동안에는 해당 기준판을 사용하는 월별 학습셋 생성을 보류합니다.

상위 폴더 쓰기 권한은 출력 폴더를 처음 만들 때 필요합니다. 기존 출력 폴더에서는 정제기들이 내부의 `.publish.lock`을 함께 사용합니다. 잠금 파일은 작업이 끝나도 남습니다. 여러 파일의 게시가 완료되면 복구 기록과 백업을 출력 폴더 안의 `.publish-cleanup-<고유 ID>`로 옮긴 뒤 정리합니다. 최초 폴더 생성과 단일 파일 교체도 이름 변경이 끝나면 게시가 확정됩니다. 임시 폴더나 백업 정리만 실패하면 경고에 해당 경로가 남으며, 게시된 결과를 다시 만들 필요가 없습니다. 복사나 교체 자체가 실패하면 원래 오류를 반환합니다.

| 모듈 | 입력과 처리 | 출력 경로 |
| --- | --- | --- |
| `seoul_srtm` | `raw/terrain/srtm/SRTMGL1.003/`의 서울 동서 타일 ZIP과 대여소 기준판별 좌표를 읽습니다. | `processed/bike/seoul/station_elevation/srtm/station_elevation.parquet` 및 원본·정제 폴더의 `manifest.json` |
| `daejeon_srtm` | `regions/daejeon/` 아래 NASA N36E127 타일 ZIP과 타슈 월별 대여소 좌표를 읽습니다. | `regions/daejeon/processed/bike/station_elevation/srtm/station_elevation.parquet` 및 원본·정제 폴더의 `manifest.json` |
| `asos_pressure --region seoul` | `raw/weather/asos/sea_level_pressure/YYYY/`에서 서울 108번 관측소의 해면기압과 품질검사 코드를 읽습니다. | `processed/weather/sea_level_pressure_hourly/YYYY.parquet` 및 `manifest.json` |
| `station_neighbors sd` | 적용 가능한 서울 대여소 좌표 기준판에서 거리순 이웃을 구합니다. | `processed/bike/seoul/mappings/sd/YYYY-MM.parquet` (기준판 월) |
| `station_neighbors od` | 서울 건별 이력에서 월초 이전에 완료된 이동을 양방향으로 합산합니다. | `processed/bike/seoul/mappings/od/YYYY-MM.parquet` (적용 월) |
| `station_dc` | 서울 적용 월 직전 최대 12개월의 대여·반납량으로 수요 상관관계(DC) 이웃을 선정합니다. | 로컬 `data/seoul_dc/v1/YYYY-MM/` (적용 월) |
| `recent_usage` | `processed/bike/seoul/rental_10min/`의 당월 집계와 전월 마지막 한 시간으로 직전 10·30·60분 대여·반납량을 계산합니다. | `processed/bike/seoul/features/recent_usage/YYYY-MM.parquet` |
| `rental_status` | 서울 10분 실적과 정각 재고로 기록·확인된 0건·추정 0건·미확인을 구분합니다. 사후 분석에만 사용합니다. | `processed/bike/seoul/rental_status_10min/v1/YYYY-MM.parquet` |
| `rental_profile` | `processed/bike/seoul/rental_10min/`의 과거 집계로 적용 월의 평소 이용량과 출퇴근 순유입량을 계산합니다. | `processed/bike/seoul/features/rental_profile/YYYY-MM.parquet` |
| `station_capacity` | `raw/bike/seoul/station/`의 CSV·XLSX와 `processed/bike/seoul/station/station_weather_grid_snapshots.csv`를 연결해 대여소별 거치대 수를 정제합니다. | `processed/bike/seoul/station/station_capacity_snapshots.csv` |
| `rental_10min` | `raw/bike/seoul/rental_history/`의 ZIP·CSV에서 대여와 반납을 발생 대여소·시각별로 집계합니다. `--january`로 전년 12월 대여분의 1월 반납을 반영할 수 있습니다. | `processed/bike/seoul/rental_10min/YYYY-MM.parquet` |
| `inventory_hourly` | `raw/bike/seoul/inventory_hourly/`의 ZIP·CSV에서 정각 실측 재고를 읽습니다. | `processed/bike/seoul/inventory/YYYY-MM.parquet` |
| `inventory_recent` | `raw/bike/seoul/inventory_recent/`의 날짜·정각별 API 페이지와 `seoul_bike_inventory_hourly_*.csv`를 합칩니다. | `processed/bike/seoul/inventory_recent/station_inventory_recent.{parquet,csv}` |
| `station_transit_map` | 대여소 좌표와 `raw/transit/seoul/`의 버스 정류장·지하철역 위치 기준판을 반경으로 연결합니다. | `processed/bike/seoul/features/station_transit_map/YYYY.parquet` |
| `transit_ridership_hourly` | `raw/transit/seoul/`에서 정류장·역별 시간 승하차를 정리합니다. 거리 매핑을 지정하면 대여소 주변 승하차도 합산합니다. | `processed/bike/seoul/features/transit_hourly/YYYY.parquet`, `station_transit_hourly/YYYY.parquet` |
| `station_event_map` | `raw/event/seoul/history/`의 문화행사 CSV와 대여소 좌표에서 행사 일정과 거리 매핑을 만듭니다. | `processed/bike/seoul/features/station_events/YYYY/`의 `event_schedule.parquet`, `station_event_venues.parquet` |
| `sdot` | `raw/population/seoul/sdot/`의 주간 관측 CSV, 센서 위치 XLSX와 대여소 위치 기준판을 연결합니다. | `processed/population/seoul/sdot/station_foot_traffic/YYYY-MM/`의 `features.parquet`, `manifest.json` |

교통 승하차 집계 반경은 매핑을 만들 때 지정한 후보 반경 이내여야 합니다. 후보 반경을 기록하지 않은 기존 매핑에서 집계 반경이 확인 가능한 최대 링크 거리를 넘으면 해당 연도 매핑을 다시 생성합니다. 정류장·역 실적과 대여소 주변 집계를 함께 게시하다 중단되면 같은 `--station-map`을 지정해 재실행합니다. 두 파일의 게시가 끝날 때까지 학습셋 생성은 해당 연도의 주변 집계를 사용 가능한 입력으로 표시하지 않습니다.
