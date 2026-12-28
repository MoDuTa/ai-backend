# 모델 운영 및 장애 대응

[문서 목차](../README.md)

작업을 재시도하기 전에 지역, 기준 시각, 실행 ID와 마지막 정상 단계를 기록합니다. 원본과 이전 배포 판본을 보존하고 임시 자료에서 복구 절차를 확인합니다.

- [장애별 첫 조치](#장애별-첫-조치) · [재생 형식 2 롤백](#재생-형식-2-도입-후-롤백) · [대기열 복구와 결과 확인](#대기열-복구와-결과-확인) · [자동 수집과 누락 복구](#자동-수집과-누락-복구)
- [Drive 권한과 PC Worker](#drive-권한과-pc-worker) · [원격 학습 요청 서버](#원격-학습-요청-서버) · [정책 체크포인트와 재개](#정책-체크포인트와-재개)
- [실시간 대여 이력의 누락 점검](#실시간-대여-이력의-누락-점검)

## 장애별 첫 조치

| 증상 | 먼저 확인할 것 | 복구와 확인 |
|---|---|---|
| 수집 누락 | 시간대별 응답과 수집 기록, 권한, 누락 기간 | 필요한 구간만 보완하고 건수와 시각을 대조합니다. 누락을 0건으로 채우지 않습니다. |
| 학습 시작 전 대기 | 다른 PC 작업이나 등록 잠금, 실행 횟수 | 등록이 끝난 후 대기열 실행을 다시 누릅니다. 같은 요청을 중복 등록하지 않습니다. |
| 학습·게시 중단 | 월별 입력의 버전과 체크섬, 임시 디스크, 완료된 타깃 | 설정을 바꾸지 않고 마지막 정상 단계에서 재개합니다. 체크섬 불일치 시 이전 결과를 유지하고 원인을 찾습니다. |
| 추론 지연·실패 | 요청 ID, tenantId, 계획 유형, 유효 기간과 응답 버전 | [오류별 재시도 규칙](../inference/api.md#5-오류와-재시도)을 따릅니다. 미수신을 0대나 미지급으로 바꾸지 않습니다. |
| 배포 후 결과 차이 | 이미지·예측기·정책·피처 판본, 지역별 고정 입력 | 새 판본 적용을 보류하고 검증된 직전 조합으로 복원합니다. 두 계획의 응답과 버전을 다시 비교합니다. |

복구 내역에는 영향받은 기간과 지역, 변경 전후 판본, 재검증 결과를 남깁니다. 실제 운영 배포 승인은 [모델 이력](model-versions.md)에서 별도로 기록합니다.

## 재생 형식 2 도입 후 롤백

**구판 `371ebac8`**은 형식 1 재생만 읽는다. 이 구판으로 돌아갈 때 형식 2가 조회 경로에 남아 있으면 최종 시험의 날짜 검사가 중단된다. **후보 검증 판본**은 해당 후보를 검증한 실행 코드로, 후보에 기록된 `code_sha256`과 일치해야 한다. 구판으로 복귀하는 것만으로 기존 후보의 개봉 자격이 보장되지는 않는다.

1. 모든 실행기를 중지하고 지역별 학습·재생·일괄 결과와 `MODUTA_RL_STATE_DIR`의 사용 원장·잠금, 작업 폴더의 구형 원장을 함께 백업한다. 이전 버전에서도 동일한 원장 위치를 사용한다.
2. 현행 코드에서 지역별 `read_replay_day`로 사용일을 확인한다. 형식 2의 모든 날짜가 해당 지역 `usage.json`에 있는지 대조한다. 누락되면 원래 사용 근거를 확인해 `record_usage`로 보완한다. 손상이나 지역 불일치가 있으면 시험을 보류한다. 복귀할 코드가 읽지 못하는 재생은 원장 대조를 마친 뒤에만 조회 경로 밖의 지역별 읽기 전용 보관소에 보존한다. 명세의 형식 번호를 고치지 않는다.
3. 다음 두 경로 중 하나를 선택한다. 어느 경우에도 원장과 시험 잠금을 옮기거나 초기화하지 않는다.
   - **기존 후보 유지** · 후보 검증 판본을 수정 없이 복원한다. [시험 개봉 검사](../../src/ai_backend/rebalancing/evaluation/holdout.py)에서 코드 해시와 정책·모델·입력·설정이 모두 일치해야 한다. 형식 2 체크포인트로 검증한 후보라면 형식 2 체크포인트를 읽는 검증 당시 코드가 필요하다.
   - **코드 변경 후 새 후보 선정** · 구판의 재생 판독기를 수정하면 재배치 패키지의 [코드 해시](../../src/ai_backend/rebalancing/version.py)가 바뀐다. 해시 불일치로 개봉을 거부하면 후보와 예약일은 소진되지 않는다. 재생 판독기만 수정한 경우 [구판의 체크포인트 로더](https://github.com/MoDuTa/ai-backend/blob/371ebac88c2bd1d8eefe2727d1c35c1a808490ba/src/ai_backend/rebalancing/policy_checkpoints.py#L76)는 여전히 형식 1만 읽는다. 변경한 코드에서 불러올 수 있는 정책을 준비하고 일괄 검증을 거쳐 새 후보를 선정한다. 기존 기록의 해시를 덮어쓰지 않는다.
4. 복제본에서 복귀한 코드가 지원하는 재생을 읽고 과거 사용일과 이전 잠금을 계속 차단하는지 확인한다. 팀 제외일도 다시 전달한다. 이전에 제외한 날짜가 하나라도 허용되거나 사용 이력을 확인할 수 없으면 최종 시험을 재개하지 않는다.

## 대기열 복구와 결과 확인

#### 대기열 DB 복구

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

## 자동 수집과 누락 복구

### 서울·대전 실시간 원본 수집

GitHub Actions의 **실시간 재고 및 날씨 수집**에서 수동 실행할 항목을 고를 수 있습니다. 예약 실행은 기본 브랜치인 `develop`에 워크플로우가 반영된 뒤 시작합니다. 표준 라이브러리로 API를 조회하고 수집 전용 rclone 설정의 `gdrive` 원격과 지정한 폴더 ID로 업로드합니다.

| 실행 항목 | 한국 시각의 실행 계획 | MoDuTa-Realtime 안의 상대 경로 |
| --- | --- | --- |
| inventory | 매시 03·13·23·33·43·53분 | `{seoul,daejeon}/inventory/YYYY-MM-DD/HHmm.json.gz` |
| rental_history | 매시 02·12·22·32·42·52분 | `seoul/rental_history/수집일/HHmm/대여일_HH.json.gz` 및 `수집일/backfill/대여일_HH.json.gz`, 보완 시 `backfill-1/`·`backfill-2/` |
| weather | 매시 52분 | `weather/{observation,ultra_short_forecast}/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| forecast | 02·05·08·11·14·17·20·23시 22분 | `weather/short_forecast/YYYY-MM-DD/HHMM/nx_ny.json.gz` |
| daily | 매일 00:20 | `{seoul,daejeon}/station_info/YYYY-MM-DD.json.gz`, `seoul/hourly_inventory/YYYY-MM-DD/HH00.json.gz` |

- 서울 재고는 [따릉이 실시간 대여정보](https://data.seoul.go.kr/dataList/OA-15493/A/1/datasetView.do), 대전 재고는 [타슈 자체 Open API](https://bikeweb.tashu.or.kr/noticeDetail.do?seq=50)를 사용합니다. 대전 기준정보는 [전국 공영자전거 API](https://www.data.go.kr/data/15126639/openapi.do), 서울 기준정보는 해당 일자의 따릉이 재고 응답에 포함된 대여소 정보입니다. 타슈의 `parking_count`는 대여 가능 대수이며 수용량은 결측으로 둡니다.
- [서울 정각 이력](https://data.seoul.go.kr/dataList/OA-20447/A/1/datasetView.do)은 최근 7개 달력일에서 실행 시점보다 3시간 이상 지난 정각 중 누락된 파일을 수집합니다. 실시간 재고 파일명은 실제 실행 시각을 10분 단위로 내린 값입니다. 관측 지연을 확인할 때 원본 각 페이지의 `collected_at`을 사용합니다. 재고 차이를 실제 대여·반납 이벤트로 처리하지 않습니다.
- **서울 API 전송 보안** — 건별 대여이력은 실시간 재고와 같은 서울시 공식 주소 HTTP 8088을 사용합니다. 별도 포트 설정 없이 예약과 수동 수집이 실행됩니다. 요청 경로의 인증키와 응답 데이터가 네트워크에서 노출되거나 변조될 수 있습니다. 대여이력 수집기는 리다이렉트를 차단하고 요청 URL과 응답 오류 원문을 로그에 남기지 않습니다. 이 조치로 전송 구간이 암호화되지는 않습니다.
- **병합 후 확인** — Actions의 실시간 재고 및 날씨 수집에서 develop 브랜치와 rental_history 항목을 선택해 실행합니다. Drive에서 해당 회차의 세 시간대 파일과 응답 건수를 확인하고, Pages 게시 후 자동 수집 현황과 대조합니다. 응답이 비어 있으면 이후 회차와 전날 보정 결과를 함께 확인합니다.
- [서울 건별 대여이력](https://data.seoul.go.kr/dataList/OA-15182/A/1/datasetView.do)은 기존 `SEOUL_API_KEY`로 `tbCycleRentData`를 대여 시각별로 조회합니다. 대여일 표기는 `YYYYMMDD`, 수집일은 KST `YYYY-MM-DD`입니다. 매 회차 현재와 직전 두 시간을 다시 읽습니다. 04시부터 전날 24시간을 수집하며 같은 날 후속 회차에서 빠진 시간대를 채우고 부분 수집된 시간대를 보완합니다. 보정본도 수신 당시의 잠정치입니다.
- GitHub 예약과 별도로 cron-job.org를 쓰려면 병합 후 기존 `collect-realtime.yml` 호출을 복제해 `2-52/10 * * * *`와 `{"ref":"develop","inputs":{"kind":"rental_history"}}`를 지정합니다. 재고와 다른 실행 그룹에서 처리하고 같은 회차의 기존 파일은 건너뜁니다. 페이지 누락, 응답 오류, 전체 행 검증 실패 시 해당 시간 전체를 최대 두 번 더 조회합니다. 한 회차의 수집 예산은 7분입니다.
- [기상청 실황·예보](https://www.data.go.kr/data/15084084/openapi.do)는 서울·대전 대여소 매핑의 `distinct_needed_cells.csv`에서 확인한 좌표를 [격자 목록](../../src/ai_backend/collection/grids.csv)에 보관합니다. 두 지역에 같은 좌표가 있으면 한 번만 조회합니다. 발표 후 대기 시간은 실황 40분, 초단기예보 45분, 단기예보 15분입니다. 학습 입력은 예측 당시 수신한 회차를 사용하며, 예보 대상 시각과 발표 시각을 분리합니다.
- 필요한 저장소 Secrets는 `RCLONE_CONFIG`, `SEOUL_API_KEY`, `TASHU_API_KEY`, `DATA_GO_KR_API_KEY`입니다. 기상청 공공데이터포털 서비스와 전국 API는 `DATA_GO_KR_API_KEY`를 사용합니다. 기상청은 53격자 기준 하루 2,968호출(상품·격자당 1페이지, 재시도 제외)을 계획합니다. 서울시 원본은 제공 기관의 HTTP 8088 엔드포인트를 사용합니다.
- 원본 파일은 gzip JSON이며 최상위 `schema_version`, `run_started_at`, `pages`와 각 페이지의 `collected_at`, `response`를 보존합니다. 원격에 존재하는 단위는 건너뛰고 일부 단위가 실패하면 완성된 파일과 `metadata/failures/` 보고서를 게시한 뒤 워크플로우를 실패로 표시합니다. 수집 지연이나 누락은 Actions 이력과 실제 수신 시각으로 확인합니다.

로컬 실행 시 키를 환경 변수에 설정합니다. `--list-keys`로 API 호출 없이 대상 경로를 확인할 수 있습니다. 월별 변환은 원본 폴더와 출력 루트를 각각 지정합니다.

```powershell
uv run --locked python -m ai_backend.collection.realtime inventory --output data/realtime
uv run --locked python -m ai_backend.preprocessing.realtime_month data/realtime daejeon/inventory 2026-12 --output data/realtime_processed
```

재고 Parquet은 대여소·수신 시각별로 원천 ID, 학습용 대여소 번호, 재고 및 좌표를 저장합니다. 원천 관측 시각이 있는 서울 정각 이력에서만 `observed_at`을 채웁니다. 날씨 Parquet은 격자·발표 시각·대상 시각·요소별로 행을 만들고, 강수량 구간 같은 원문 값을 유지합니다. 문화행사·POI는 실시간 수집 범위에서 제외합니다.

#### 서울 건별 대여이력 품질 확인

수집기는 대여 시간대별로 정상 거래를 저장합니다. 개별 행의 대여소 번호, 시각, 반납 정보, 이용 시간·거리 등이 잘못되면 그 행만 제외하고 첫 번째 오류 사유를 집계합니다. 정상적인 빈 응답은 0행으로 보관합니다. 응답에 행이 있었지만 전부 잘못된 경우에는 실패로 기록하고 파일을 만들지 않습니다.

- **페이지 조회** — 다음 시작 번호는 필터링 전 행 수로 계산합니다. 매 페이지에서 해당 응답이 밝힌 총건수와 받은 행 수를 대조합니다. 조회 도중 총건수가 늘어도 최초 총건수에 해당하는 마지막 페이지까지만 읽고 그 페이지의 새 행까지 포함합니다. 감소 시 최신 끝에서 멈춥니다. 조회 중 순서가 바뀌거나 범위 밖으로 밀린 거래가 있을 수 있으므로 다음 회차 및 전날 보정본과 함께 확인합니다.
- **중복 처리** — 자전거 ID·대여 시각·대여소 번호가 같으면 한 건을 저장합니다. 뒤쪽 페이지에서 반납이 확인되면 대여 최초 수신 시각을 유지하고 반납 확인 시각은 해당 페이지에서 가져옵니다. 같은 조회에서 반납 시각이나 장소가 충돌하면 대여만 남기고 반납은 미확정으로 둡니다.
- **원본 확인** — 각 페이지의 `response.reported_total`은 API가 알린 총건수, `raw_rows`는 해당 페이지 수신 행 수, `total`은 파일 전체의 저장 거래 수입니다. 첫 페이지의 `response.quality`에는 시간대별 집계가 들어갑니다. 수신 행 수는 저장 거래 수와 오류 제외 행 수, 중복 행 수의 합입니다.
- **실행 보고서** — Drive의 `metadata/runs/rental_history/YYYY-MM-DD/<실행 ID>-<시도>.json`에서 `collection_summary.rental_quality`를 파일별로 확인합니다. `rejected_by_reason`은 고정된 사유별 제외 건수입니다. 마지막 시도에서 전부 무효인 시간대도 검증 결과를 남깁니다. 기존 파일의 거래 행은 신규 저장 행 수에서 제외합니다.
- **자동 수집 현황** — 파일 확보 수와 함께 오류 제외(`invalid_rows`), 중복(`duplicate_rows`), 반납 충돌 거래(`return_conflicts`), 페이지 간 총건수 변경 횟수(`total_changes`)를 확인합니다. 반납 충돌은 중복 통계와 겹칠 수 있습니다. 성공한 회차도 이 수치가 있으면 품질을 확인하세요. 원본 품질을 복구하지 못한 경우 공개 현황에 ‘품질 미확인’ 파일 수를 표시하며 파일 경로는 공개하지 않습니다. 파일 확보 여부만으로 실제 거래의 완전성이나 이용량 0건을 판단할 수 없습니다.

##### 부분 보정본과 보고서 재시도

로컬에서 `--output data/realtime`을 쓰면 대여이력 상태 파일은 기본적으로 `data/realtime.receipts/`에 저장합니다. 상태를 기록할 수 있는지 API 요청 전에 임시 파일로 확인합니다. 권한 오류가 나면 `--receipts data/rental-receipts`처럼 원본 폴더 밖의 쓰기 가능한 경로를 지정하고, 재실행할 때도 같은 경로를 사용하세요.

로컬에서는 상태 폴더의 `.local/`에 출력 루트와 원본 파일의 SHA-256을 반영한 확인 기록을 둡니다. 같은 상대 경로라도 출력 루트나 원본이 달라지면 품질을 다시 확인합니다. 판본 정보가 없는 이전 로컬 기록은 최초 재확인 때 경고가 다시 표시될 수 있습니다. Drive에는 기존 형식의 게시 상태만 올립니다.

**2차 보완 실패를 복원하는 기준**은 최초 보정본이 로컬에 있을 때 1차 부분 보완본을 어떻게 확인했는지에 따라 달라집니다. Drive 목록의 실패 표시만으로 로컬 보완 횟수를 차감하지 않습니다.

| 실패 당시 1차 부분 보완본 확인 방법 | 같은 출력 폴더에 1차 파일을 복사한 뒤의 동작 |
| --- | --- |
| 로컬 파일에서 해시 확인 | 최초 보정본과 1차 보완본의 해시가 모두 같으면 기존 2차 실패를 복원합니다. |
| Drive의 `partial` 표시만 확인 | 최초 보정본 해시와 원격 경로로 기록합니다. 로컬 복사 후에는 파일 해시를 사용하므로 경로로 기록한 실패는 재사용하지 않습니다. 원격 파일은 같은 경로에 덮어쓰지 않는다고 가정합니다. |
| Drive에 `partial` 표시가 없어 `--prior`에서 파일을 읽고 부분 보완본으로 확인 | 이미 1차 해시를 기록했으므로 최초 보정본이 그대로이고 복사한 파일의 해시가 같으면 2차 실패를 복원합니다. 같은 보완 번호를 다시 조회하지 않습니다. |

대여이력 수집이 실패하거나 일부 조회를 미루면 실행 요약보다 실패 보고서를 먼저 저장합니다. 보고서 저장 후 상태 기록 전에 중단돼도 같은 수집일에 다시 실행하면 원본 판본이 일치하는 보고서에서 소진한 보완 횟수를 복원합니다. 미룬 조회는 횟수에서 차감하지 않습니다.

대여이력 수집기가 같은 출력 폴더에서 겹쳐 실행되면 먼저 저장된 원본을 유지합니다. 뒤늦게 완료된 실행은 해당 파일을 건너뛰고 저장하지 않은 응답의 거래 수와 품질 경고를 집계하지 않습니다. POSIX에서는 하드 링크를 지원하는 로컬 파일시스템을 사용하세요.

대여이력 수집 시 `--summary`에는 실행마다 새 파일명을 지정하세요. 예를 들어 첫 실행에 `data/summary-01.json`을 썼다면 같은 회차를 다시 실행할 때는 `data/summary-02.json`을 사용합니다. 이미 보고한 경고는 다음 요약에 중복 집계하지 않으므로 기존 요약을 보존합니다. 지정한 파일이 이미 있으면 API 호출 전에 중단하며, 수집 중 다른 실행이 만든 요약도 덮어쓰지 않습니다.

`--summary`에 지정한 JSON을 저장한 뒤에만 `reported`와 `partial`을 기록합니다. 저장에 실패하거나 요약을 생략했다면 같은 회차를 같은 폴더에서 다시 실행할 때 저장된 원본에서 품질 경고를 복구합니다. 마지막 조회까지 모든 행이 무효인 시간대는 원본이 없어 다음 회차에 새로 조회해야 합니다. 이때 요약 저장이 실패해도 제외 건수는 표준 출력과 별도 실패 보고서에 남깁니다. 요약을 생략해도 실패 보고서에서 재시도 소진이 확인된 보완 요청은 한도에 포함됩니다.

1. **전날 보정** — 저장된 거래 중 오류 행 제외, 반납 충돌, 총건수 변동 중 하나라도 있으면 이후 회차에 해당 대여 시간대를 다시 조회합니다. 단순 중복만 있으면 재조회하지 않습니다. 첫 파일을 보존하고 순서대로 `backfill-1/`, `backfill-2/`에 저장합니다. 정상 결과를 얻으면 멈춥니다. 보완 회차에서 첫 조회와 두 번의 재시도가 모두 실패하면 1회로 셉니다. `SEOUL_API_KEY`가 없거나 공백이면 설정 오류로 보고하고 대기나 횟수 차감 없이 다음 실행에서 같은 번호를 사용합니다. 마감 때문에 시작하지 못했거나 재시도를 끝내지 못한 요청은 차감하지 않습니다. 마지막 조회 도중 마감되거나 HTTP 내부 재시도를 기다릴 시간이 부족한 경우도 포함합니다. 마감으로 중단된 요청은 실패 보고서에 `retry_incomplete: true`로 표시하고 다음 회차에 같은 보완 번호로 다시 조회합니다. 횟수 제한은 원본과 상태 파일이 Drive에 반영된 경우에 적용됩니다.
2. **게시 확인** — Actions는 원본 업로드, 실행 결과 기록, 보고서 게시가 모두 성공한 뒤 `metadata/rental_history/수집일/회차/대여일_HH.*.json`에 실행 보고서에서 확인한 파일별 상태만 남깁니다. 요약이 없으면 상태 파일을 게시하지 않습니다. 일부 수집이 실패해도 보고서에 근거가 있는 항목은 게시합니다. `partial`은 보완 대상, `failed`는 실패한 보완 시도, `reported`는 보고가 끝난 보정본 또는 경고가 있는 최근 파일입니다. 정상 최근 파일은 별도 상태를 남기지 않습니다.
3. **보고서만 누락** — 다음 실행 계획에 같은 원본이 있으면 게시 확인이 없는 파일만 별도로 받아 검증된 품질 건수를 이번 실행에 반영합니다. 보관 원본 다운로드는 재시도를 포함해 60초 후 종료를 요청하고, 응답이 없으면 5초 뒤 강제 종료합니다. 시간 초과나 오류가 발생해도 이미 받은 파일을 검증하고 새 회차 수집을 계속합니다. `quality_restored`에 복구한 경로, `quality_unavailable`에 읽지 못했거나 품질 필드가 없는 경로를 남깁니다. 반납 충돌 건수가 중복 건수를 넘으면 품질 미확인으로 분류하고 해당 통계로 보완 조회를 시작하지 않습니다. 새 조회와 복구 경고가 함께 기록될 수 있습니다. 보고서 게시 뒤 상태 파일만 누락되면 경고가 다시 나타날 수 있으므로 파일별 경로로 대조하세요.
4. **과거 회차** — 최근 세 시간대의 저장 경로는 10분마다 바뀝니다. 이미 계획에서 빠진 회차나 최초 실행 ID의 보고서가 필요하면 Actions의 `collection-reports-…` 보관본에서 실행 ID·날짜·내용을 확인하고 Drive의 원래 보고서 경로에 누락본만 복원합니다. 원본만으로 최초 실행의 시작·종료 시각과 모든 실패 사유를 재구성할 수 없습니다.

#### 서울 건별 대여이력 중복 제거와 수신 지연 분석

원본 루트에는 `seoul/rental_history`가 있어야 합니다. 대여 월 기준으로 모으므로 월말 대여분은 다음 달 1일 보정 파일까지 동기화한 후 실행합니다. 아래 경로는 원본을 로컬에 복사한 경우의 예시입니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.rental_history_month data/realtime 2026-12 --output data/realtime_processed
```

- 파일 교체가 중단되면 [중단된 정제 게시 복구](../platform/guide.md#중단된-정제-게시-복구) 절차에 따라 `uv run --locked python -m ai_backend.preprocessing.publication --inspect data/realtime_processed/seoul/rental_history`로 복구할 파일 두 개를 확인합니다. 확인한 64자리 값을 `$expected`에 담아 `uv run --locked python -m ai_backend.preprocessing.rental_history_month --recover 2026-12 --output data/realtime_processed --expect "$expected"`로 해당 월의 두 결과를 이전 상태로 되돌립니다. 원본을 읽지 않으며 새 결과를 게시하지 않습니다. 미완료 기록이 없으면 `recovered`가 `false`입니다. 다른 달의 게시 기록이 있으면 그 달을 지정하세요. 복구 후 원본 오류를 바로잡고 다시 정제합니다.
- 출력은 `data/realtime_processed/seoul/rental_history/2026-12.parquet`과 `2026-12.delays.json`입니다. 새 스냅샷을 합쳐 다시 만들 때는 전체 원본을 유지하고 `--overwrite`를 붙입니다. 일부 날짜만 있어도 실행되므로 `snapshots`와 `rental_hours`로 입력 범위를 확인합니다.
- 자전거 ID·대여 시각·대여소 번호가 같은 거래는 한 행으로 합칩니다. 확인된 반납을 우선합니다. 여러 파일의 반납 시각이나 장소가 충돌하면 해당 거래의 최초 대여 수신 시각은 보존하고 반납 시각·장소·최초 수신 시각·지연·이용 시간·거리를 비웁니다. 이후 회차가 일치해도 충돌은 유지합니다. 페이지 누락 등 구조 오류는 여전히 게시를 중단합니다. `collected_at`은 선택된 행의 페이지 수신 시각입니다. 성별·생년·사용자 구분은 저장하지 않습니다.
- `rent_first_seen_at`과 `return_first_seen_at`은 해당 정보를 처음 확인한 페이지의 수신 시각(KST)입니다. 예측 시점까지 확인된 이벤트만 각각 사용합니다. 반납 장소·이용 시간·거리는 반납 확인 전에는 사용하지 않습니다. 월초 반납을 집계할 때는 전월 대여분도 읽습니다.
- 지연은 최초 수신 시각에서 실제 대여 또는 반납 시각을 뺀 초 단위 값입니다. 보고서는 대여와 반납별 표본 수, 중앙값, 95백분위수, 600초 이내 수신 건수·비율을 표시합니다. 반납 미확인 건은 `pending_returns`로 따로 세고 반납 지연 계산에서 제외합니다. 수신 지연에는 수집 주기와 누락 영향도 포함됩니다. 10분 이내 수신율만으로 모든 거래의 확보 여부를 판단할 수 없습니다.

월별 `return_conflicts`는 파일 간 충돌이 있는 고유 거래 수이며 `pending_returns`에 포함됩니다. 수집 보고서의 같은 이름은 한 번의 조회 안에서 발생한 충돌 건수입니다. 두 값을 합산하지 않습니다.

##### 서울 대여이력 배포와 롤백 점검

- **배포 순서** — 먼저 월별 변환기가 앞 페이지의 `rent_first_seen_at`을 읽는지, Pages 게시기가 `invalid_rows`·`duplicate_rows`·`return_conflicts`·`total_changes`와 품질 미확인 파일 수 `quality_unavailable`을 모두 보존하는지 확인합니다. 미확인 목록이 비어 있는 실행과 두 파일이 있는 실행을 각각 두 번 게시한 뒤 공개본을 다시 읽어 0과 2로 유지되는지 확인합니다. 목록이 없으면 0으로 채우지 않습니다. 이후 같은 버전의 수집기와 Actions 설정을 적용합니다. 원본 스키마 버전 1만으로는 호환 여부를 알 수 없습니다. 롤백 시에는 새 파일을 읽을 수 있는 변환기와 게시기를 유지하거나 변환과 게시를 일시 중지합니다.
- **수집기 롤백 전** — 수집일(KST)별로 전날 대여 시간대의 `backfill/`·`backfill-1/`·`backfill-2/` 원본과 `partial`·`failed` 상태, 실행 보고서를 대조합니다. 구버전 수집기는 기존 파일이 있으면 건너뛰므로 남은 보완을 이어 가지 않습니다. 보완 대상이 있으면 해당 수집일이 끝나기 전에 호환되는 수집기와 Actions로 보완을 마치거나 해당 수집 작업만 호환 버전으로 유지합니다.
- **수집기 복귀 후** — 중단된 수집일·대여 시간·마지막 보완 번호·실행 ID를 기록합니다. 같은 수집일이면 04시 이후 호환 버전에서 `rental_history`를 다시 실행하고 Drive 원본과 보고서를 대조합니다. 날짜가 바뀌면 자동 계획은 다른 날을 조회합니다. 이때는 당시 수집일의 보완 대상만 별도로 대조하고, 재조회 가능한 시간대는 기존 원본을 보존한 채 누락된 보완본만 복구합니다. 조회 불가 또는 보완 한도 소진은 미복구로 기록합니다. 뒤늦게 확보한 자료의 실제 수신 시각을 과거로 소급하지 않습니다.
- **대여 지연 복구** — 구버전 변환기가 뒤 페이지의 반납 수신 시각을 최초 대여 수신 시각으로 사용했을 수 있습니다. 해당 월의 기존 출력 두 개를 백업하고 다음 달 1일 보완본까지 포함한 전체 원본으로 위 변환 명령을 새 출력 폴더에서 실행합니다. 중복 거래의 최초 수신 시각, 스냅샷 수, 지연 표본을 대조한 뒤 기존 출력 경로에 `--overwrite`로 재생성합니다. `--recover`는 중단된 게시에만 사용합니다.
- **Pages 경고 복구** — `collection-status-data`의 현재 커밋을 보관합니다. 별도 작업 사본에서 게시 워크플로우와 같은 Drive 조회 환경으로 `python -m ai_backend.collection.publish_status --archive <사본의 status 경로> --date YYYY-MM-DD`를 실행합니다. 네 품질 지표만 있고 `quality_unavailable`이 없는 실행은 Drive 보고서를 재조회해 누락된 건수만 채웁니다. 보고서에 값이 없으면 기존 지표를 유지하고 미확인 건수는 비워 둡니다.
- **복구 검증** — 네 지표까지 사라진 구버전 이력은 Drive 보고서가 온전한 실행 ID만 사본의 `status/YYYY-MM-DD.json`의 `rental_runs`에서 제외한 뒤 위 명령을 다시 실행합니다. 자정 경계라면 다음 날도 순서대로 재게시해 `rental_carryover`를 대조합니다. 실행 ID가 모두 유지되고 네 지표와 `quality_unavailable`이 Drive 보고서와 일치하는지 확인합니다. 이 값은 원본 목록 길이와 같은 0 이상의 정수여야 하며 경로·거래 정보는 공개하지 않습니다. 오늘·어제도 함께 갱신되므로 검증한 날짜만 최신 이력에 반영하고 Pages를 다시 게시합니다.

#### 수집 실행 이력과 일일 재고 누락 확인

- 각 실행의 보고서는 `metadata/runs/<종류>/<시작일 KST>/<Actions 실행 ID>-<시도 번호>.json`에 보관합니다. 실행 예정·시작·종료 시각, 시작 지연(초), Drive 조회·수집·원본 업로드·일일 검사 결과와 수집 요약(계획·저장·건너뜀·실패)을 기록합니다. 원본 업로드 결과와 보고서 게시 단계는 Actions에서 각각 확인할 수 있습니다. Drive 게시 실패 시 작업 화면의 `collection-reports-…` 아티팩트에서 보고서를 30일 동안 확인할 수 있습니다.
- 예약 이벤트에 정확한 회차 시각이 있으면 그대로 사용합니다. cron만 전달되면 GitHub 실행 생성 시각 이전의 가장 가까운 예정 시각을 추정하고 `scheduled_at_source=estimated_from_run_created_at`으로 표시합니다. 이벤트 생성 자체가 한 주기 이상 늦으면 실제 예약 회차와 다를 수 있습니다. 수동 실행의 예정 시각·지연은 null입니다. 실행 시작은 러너의 첫 단계, 종료는 수집·원본 업로드·일일 검사 후 보고서를 작성하는 시점입니다.
- 일일 작업은 전날(KST) 서울과 대전의 00:00~23:50 재고 파일을 각각 144개와 대조합니다. `metadata/inventory_coverage/YYYY-MM-DD/<실행 ID>-<시도 번호>.json`에서 지역별 보유·누락 개수와 누락 구간 시작 시각을 확인합니다. 예를 들어 07:03 예정 작업이 07:14에 수집을 시작해 07:10 파일만 남겼다면 07:00은 누락입니다. 이는 파일 존재 기준이며, 대여소마다 원천에서 측정한 시각이나 누락 원인은 원본·실행 기록과 함께 확인합니다. Drive 조회 실패는 검사 실패로 기록하고 누락 개수를 확정하지 않습니다.

대시보드의 **자동 수집 현황**은 [GitHub Pages 날짜별 JSON](https://moduta.github.io/ai-backend/status/YYYY-MM-DD.json)에서 서울·대전 현황을 함께 읽습니다. URL의 `YYYY-MM-DD`를 KST 날짜로 바꾸세요. 팀원은 로그인이나 실시간 Drive 경로 설정 없이 날짜와 지역 카드를 선택할 수 있습니다. 확보 회차는 표시된 점검 시각까지 Drive에서 확인된 10분 단위 파일입니다. 같은 이름의 폴더는 ID별로 조회하고 같은 회차를 한 번만 셉니다. 게시 전 날짜와 네트워크 오류는 별도로 표시합니다. GitHub 예약과 외부·수동 호출 모두 최근 실행에 포함합니다.

**운영 설정** — 저장소의 Settings → Pages → Build and deployment → Source에서 **GitHub Actions**를 한 번 선택합니다. `develop`에 게시 워크플로우가 반영되면 **수집 현황 Pages 게시**를 수동 실행해 첫 배포를 확인할 수 있습니다. 이후 수집 또는 복구 워크플로우가 종료될 때마다 KST 오늘·어제의 현황을 대조합니다. 특정 과거 날짜를 게시하거나 재집계할 때는 수동 실행의 `date`에 날짜를 입력합니다. 이전 날짜의 요약은 전용 `collection-status-data` 브랜치에 보존하고, 기존 홈페이지·개인정보처리방침·이용약관과 날짜별 JSON을 함께 배포합니다. 게시 작업이 실패하면 이전 배포와 점검 시각이 유지됩니다. 개별 기상 파일 조회만 실패하면 해당 실행은 미확인으로 게시합니다. 공개 항목은 지역별 확보 시각, 실행 ID·시각·방식, 수집·업로드 결과와 건수, 기상 대조 건수입니다.

**서울 건별 대여·반납**은 수집 시작 시각을 10분 단위로 내린 회차별로 최근 세 시간대의 파일 확보 여부를 보여줍니다. 실행 이력은 작업 시작일에 남고, 자정을 넘겨 수집을 시작한 경우 회차와 신규 행은 실제 수집일에만 집계합니다. 실행 시간 제한으로 미시도 파일이 남으면 신규 저장 또는 기존 파일이 있는 경우 부분 성공, 모두 미확보이면 실패로 표시합니다. 신규 행 수에는 반복 조회가 포함됩니다. 업로드 보고서를 기준으로 하며, 거래 행이나 자전거 ID는 Pages에 공개하지 않습니다. 전날 보정 진행률은 기본 보정본이나 보완본이 있는 대여 시간대를 한 번씩 셉니다. 추가 조회가 실패하거나 미뤄져도 이미 확보한 시간대는 유지하며, 보정 행 수에는 이번에 새로 저장한 행만 더합니다. 전날 보정은 늦게 공개된 거래를 보완하지만 빠진 과거 회차의 최초 수신 시각은 복원할 수 없습니다.

**대여이력 보고서 장애와 롤백** — 대여이력 목록 조회·복사에 실패하거나 날짜당 120초를 넘기면 이전 공개 기록을 유지하고 해당 항목에 조회 미확인을 표시합니다. 재고·날씨 현황은 계속 갱신합니다. 다음 게시에서 다시 대조합니다.

이전 게시기로 롤백하면 다시 쓴 날짜에서 `rental_runs`가 사라질 수 있습니다. 롤백 전 `collection-status-data`의 커밋을 기록하고 Drive의 `metadata/runs/rental_history/` 보고서를 보존하세요. 새 게시기로 돌아온 뒤 **수집 현황 Pages 게시**를 실행합니다. 오늘·어제 외에 롤백 기간에 다시 게시한 날짜도 `date`로 각각 지정하고 해당 날짜 JSON의 `rental_available`과 `rental_runs`를 확인합니다. Drive 보고서가 없으면 기존 커밋의 날짜별 JSON에서 해당 기록을 대조해 복원합니다.

#### 기상 누락 자동 복구

1. **정기 수집 중 재시도** — 기상청 연결 오류, HTTP 429·5xx, 일시적인 `03 NO_DATA`가 발생하면 같은 발표 시각·격자의 실패한 페이지만 1·2·4·8초 후 다시 요청합니다. 첫 요청을 포함해 페이지당 최대 5회, 총 60초 이내입니다. 복구 작업의 남은 시간이 더 짧으면 먼저 종료합니다. 모든 페이지가 검증된 격자만 저장합니다.
2. **매시 10분 복구** — [자동 수집 누락 검사 및 복구](../../.github/workflows/recover-collection.yml)가 실제 실행 시각을 기준으로 직전 24시간에 발표된 실황·초단기예보·단기예보를 검사합니다. 정기 수집 예정 시각에서 10분이 지난 발표분만 대상으로 삼습니다. Drive에 없는 파일만 요청하고 조회 기한이 짧은 실황을 오래된 순으로 먼저 처리합니다. 재고와 대여소 정보는 이 예약 작업에서 제외합니다.
3. **결과 확인** — 수집과 복구가 끝나면 [Pages 게시 작업](../../.github/workflows/collection-pages.yml)이 오늘과 어제의 현황을 다시 집계합니다. 게시 후 **자동 수집 현황 → 새로고침 → 실행 이력 → 기상만 보기**에서 확인합니다. 날짜는 최초 실행 시작일(KST)입니다. 자정 이후 복구한 전날 회차는 전날을 선택하세요.

예를 들어 23:52 수집에서 106개 중 105개를 확보하면 **최초 수집**은 **부분 성공**으로 남습니다. 다음 날 00:10 복구 후 원래 발표 시각과 격자의 파일 106개가 모두 확인되면 **기상 복구 현황**이 **복구 완료**로 바뀝니다. 실행 자체가 없던 회차도 복구 대상에 포함되며 이때는 최초 실행 행이 없으므로 Actions의 복구 보고서에서 확인합니다.

| 기상 복구 현황 | Drive 대조 결과 |
| --- | --- |
| 복구 대기 / 부분 복구 | 누락이 남아 있습니다. 처음보다 확보 건수가 늘면 부분 복구로 표시합니다. |
| 복구 완료 | 해당 회차의 모든 대상 파일이 확인됐습니다. |
| 복구 불가 | 남은 누락분이 모두 실황 API의 24시간 조회 기한을 지났습니다. 복구 보고서에서는 최종 Drive 조회 직후를 기준으로 발표 후 24시간 이상 지난 실황의 `10` 응답을 과거 조회 불가로 집계합니다. 예보와 일시적인 `03` 응답에는 이 기준을 적용하지 않습니다. |
| 미확인 / — | 미확인은 대조 실패나 기준 시각·대상 수·격자 구성 등 확인 근거가 부족한 상태입니다. 정상 수집·업로드로 별도 검사가 필요 없는 회차에는 —를 표시합니다. |

기상 수집 요약에는 `--grids`로 지정한 목록을 포함해 실제 계획에 사용한 격자 집합의 SHA-256을 `grid_sha256`으로 기록합니다. 파일 수와 격자 구성이 모두 일치할 때만 Drive 파일을 대조합니다. 해시가 없는 과거 실패 기록이나 격자 구성이 달라진 회차는 **미확인**으로 표시합니다. 격자의 나열 순서와 중복 행은 결과에 영향을 주지 않습니다.

예약을 기다리지 않고 검사하려면 GitHub Actions에서 **자동 수집 누락 검사 및 복구 → Run workflow → develop**을 선택하고 `weather_only`를 켠 뒤 날짜 두 칸을 비웁니다. 기간을 지정할 때는 `weather_only`를 끄고 시작일과 종료일을 모두 입력합니다. 이틀 전이나 그보다 오래된 날짜는 **수집 현황 Pages 게시**의 `date`로 별도 재집계합니다. 재수집한 원본의 실제 수신 시각은 유지하며, 과거 예측 시점에 아직 받지 못한 자료는 학습 입력에서 제외합니다.

#### 자동 수집 현황에서 누락 검사 및 복구

**자동 수집 현황 → 조회 날짜(KST) → 검사 기간 → 누락 검사 및 자동 복구** 순서로 실행합니다.
기본은 조회일 하루이며, 오늘을 포함한 최근 7일 안에서 조회일을 마지막 날로 지정합니다.
서울·대전 전체와 공통 날씨 격자를 함께 검사합니다. 지역 카드 선택은 시간대 표시만 바꿉니다.

- 일반 조회는 기존처럼 인증이 필요 없습니다. 복구는 `develop`에 [복구 워크플로우](../../.github/workflows/recover-collection.yml)가 반영된 뒤 사용할 수 있습니다. 운영자는 `MoDuTa/ai-backend` 한 저장소에만 Actions 읽기·쓰기가 허용된 GitHub fine-grained PAT를 로컬 `.env`의 `MODUTA_RECOVERY_TOKEN`에 넣고 `uv run --locked --env-file .env python -m ai_backend.ui.dashboard`로 시작합니다. 토큰이 있는 대시보드는 로컬에서만 사용합니다. 토큰을 Git이나 Drive에 올리지 않습니다.
- 복구는 전용 Actions 러너에서 기존 `RCLONE_CONFIG`, `SEOUL_API_KEY`, `DATA_GO_KR_API_KEY`를 사용합니다. GitHub Actions 화면에서도 **자동 수집 누락 검사 및 복구**에 시작일과 종료일을 지정할 수 있습니다. 같은 복구 요청은 순서대로 실행됩니다.
- Pages와 로컬 동기화 상태를 거치지 않고 Drive의 날짜·회차·격자별 파일 이름을 대조합니다. 같은 이름의 폴더를 모두 확인하며 Drive 조회 오류를 누락으로 세지 않습니다. 기존 파일의 내용 손상 검사는 포함하지 않습니다.
- **10분 재고**는 끝난 구간만 검사합니다. 과거 시점은 재조회할 수 없어 누락으로 남깁니다. 정기 실행 중 지역 한 곳이 실패하면 그 지역만 15초, 45초, 90초 간격으로 최대 세 번 더 요청합니다. 지역별 모든 페이지가 같은 10분 구간 안에 수신돼야 합니다. 기존 HTTP 요청 단위 재시도와 별도입니다.
- **서울 시간별 재고**는 3시간 이상 지난 정각을 조회합니다. **날씨**는 예정 시각(매시 52분, 단기예보는 02시부터 3시간마다 22분)에서 10분이 지난 발표분만 원래 기준 시각·격자로 요청합니다. 조회 기한이 지난 실황에 기상청이 코드 10을 반환하면 과거 조회 불가로 분류합니다. 다른 응답 오류는 실패 사유를 기록합니다. **대여소 기본정보**는 오늘 00:30 이후 당일분만 복구합니다.
- 검증된 원본을 최대 100개씩 기존 경로에 업로드하고 Drive에 다시 나타난 파일을 집계합니다. 40분이 지나면 묶음 안에서도 새 API 요청을 중단하고 미시도로 기록합니다. 마지막 전송에 2분, Drive 재조회에 6분을 추가로 확보해 55분 실행 제한 전에 보고서를 남깁니다. 남은 실패·미시도 항목은 같은 기간을 다시 실행해 처리합니다. 실행 요약과 14일간 보관하는 `recovery.json`에서 남은 경로와 사유를 확인할 수 있습니다. 화면을 닫아도 시작한 Actions 작업은 계속됩니다.

## Drive 권한과 PC Worker

로컬 학습에서는 동기화 폴더를 사용합니다. 원격 요청을 받을 PC에서는 아래 API 연결과 대기열을 설정합니다.

### Google Drive API 연결 확인

동기화 앱이나 드라이브 문자 없이 공유 `bike-ai`의 폴더 목록과 지역별 카탈로그를 확인합니다. 기존 대시보드와 학습 파이프라인은 계속 로컬 경로인 `MODUTA_DRIVE_ROOT`를 사용합니다. 이 CLI는 웹 사용자 로그인이나 원격 학습을 시작하지 않습니다.

1. Google Cloud에서 Drive API를 활성화하고 [웹 애플리케이션용 OAuth 클라이언트](https://developers.google.com/identity/protocols/oauth2/web-server)를 만듭니다. 승인된 리디렉션 URI에 `http://127.0.0.1:8080/auth/google/callback`을 등록합니다. 외부 테스트 앱은 접속할 계정도 테스트 사용자로 등록합니다.
2. 프로젝트의 로컬 `.env`에 `MODUTA_GOOGLE_CLIENT_FILE`(저장소 밖에 내려받은 웹용 JSON의 절대 경로)과 `MODUTA_DRIVE_FOLDER_ID`(실제 `bike-ai` 폴더 주소에서 `/folders/` 뒤의 ID)를 입력합니다. 상위 폴더나 바로가기의 ID는 사용할 수 없습니다.
3. 로그인 동안 8080 포트를 비워 두고 아래 명령을 실행합니다. 브라우저에서 10분 이내에 동의하면 폴더 조회 성공 후 갱신 토큰을 저장합니다. 이후에는 `check`만 실행해도 됩니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive login
uv run --locked --env-file .env python -m ai_backend.drive check
uv run --locked --env-file .env python -m ai_backend.drive check --region seoul
uv run --locked --env-file .env python -m ai_backend.drive check --region daejeon
```

`--region`은 `regions/<지역>/config/catalog.json`을 다운로드해 기존 카탈로그 규칙으로 검사합니다. 파일이 없거나 경로에 동명이 여러 개이면 오류로 표시합니다. 연결 성공과 지역 카탈로그 유효성은 별도로 확인할 수 있습니다.

- Google의 [drive.readonly 권한](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)은 계정에서 읽을 수 있는 모든 Drive 파일에 적용됩니다. 필요한 자료에만 접근할 수 있는 계정 사용을 권장합니다. 이 명령은 지정한 루트와 그 아래만 조회하며 공유 파일을 수정하지 않습니다.
- 갱신 토큰은 Windows의 `%LOCALAPPDATA%\MoDuTa` 또는 다른 환경의 `~/.config/MoDuTa` 아래에 사용자별 파일로 보관합니다. OAuth JSON과 토큰 파일은 Git과 공유 Drive에 올리지 않습니다. [외부 테스트 상태](https://developers.google.com/identity/protocols/oauth2#expiration)에서는 Drive 갱신 토큰이 7일 후 만료되므로 다시 `login`합니다.
- 별도 서버에서 `check`를 실행할 때는 동일 클라이언트 JSON을 비밀 파일로 마운트하고 해당 앱의 `MODUTA_DRIVE_REFRESH_TOKEN`을 서버 비밀 환경변수로 주입합니다. 이 값이 설정되면 로컬 토큰보다 우선하며 새 로그인을 차단합니다.

### Drive 작업 요청과 진행 상태

공유 Drive에 학습 요청과 상태 기록을 저장합니다. 웹과 CLI에서 등록한 요청은 실행 PC의 Worker가 처리할 때까지 대기합니다. `worker_id`는 실행할 PC, `operator_id`는 요청자를 표시합니다. 두 값은 인증 수단으로 사용할 수 없습니다.

1. 앞 절의 OAuth 설정과 `bike-ai` 편집 권한이 필요합니다. `login --jobs`에서 읽기와 [앱 파일 관리 권한](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)을 함께 허용합니다. 기존 조회 토큰과 별도로 저장합니다. 서버에서만 `MODUTA_DRIVE_JOBS_REFRESH_TOKEN`을 비밀 환경변수로 지정할 수 있습니다.
2. `check --jobs`는 루트 권한을 검사합니다. **웹·CLI에서 요청을 받기 전에 관리자 한 명이** 아래 `jobs init`을 PC ID별로 한 번씩 순서대로 실행합니다. `desktop`은 실제 `MODUTA_WORKER_IDS`에 등록한 ID로 바꿉니다. 기존 폴더는 재사용하며 등록 시에는 공용 폴더를 생성하지 않습니다. `probe`는 연결 확인용 요청과 진행·완료 기록을 남깁니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive login --jobs
uv run --locked --env-file .env python -m ai_backend.drive check --jobs
uv run --locked --env-file .env python -m ai_backend.drive.jobs init --worker desktop
uv run --locked --env-file .env python -m ai_backend.drive.jobs init --worker drive-check
uv run --locked --env-file .env python -m ai_backend.drive.jobs probe --worker drive-check --operator tester
```

서울 학습 요청 예시입니다. 실행 PC ID는 영문 소문자·숫자로 시작하며 밑줄과 하이픈을 포함해 최대 63자입니다. 요청자는 `--operator` 또는 `MODUTA_OPERATOR_ID`로 지정합니다. 제목은 앞뒤 공백을 제외한 80자 이내이며 탭과 줄바꿈 등 제어 문자는 허용하지 않습니다. 학습 월은 건너뛸 수 있고 검증 월은 마지막 학습 월 이후의 연속된 달을 지정합니다. CLI는 등록 시 파일 존재 여부를 확인하지 않습니다. 과거 요청은 계속 조회할 수 있으며 새 기준에 맞지 않는 대기 요청은 Worker가 해당 건만 실패로 기록합니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.drive.jobs submit --worker desktop --operator tester --algorithm catboost --profile features-holidays-weather-precipitation-wx2 --train 2024-01 2024-02 --validate 2024-03 --title "서울 수요 예측"
uv run --locked --env-file .env python -m ai_backend.drive.jobs list --worker desktop
$job = Read-Host '등록할 때 출력된 job-으로 시작하는 ID'
uv run --locked --env-file .env python -m ai_backend.drive.jobs show --worker desktop --job $job
```

- `bike-ai/jobs/<worker_id>/<job_id>/request.json`이 있으면 대기(`queued`, 차수 0)로 봅니다. 진행 상태는 `status-000001.json`부터 새 파일로 추가합니다. 시간은 UTC입니다. 진행률은 줄일 수 없으며 자주 쓰는 대신 단계가 바뀔 때 기록하는 것을 권장합니다. 메시지와 제목은 공유되므로 인증 정보나 로컬 경로를 넣지 마세요.
- `--revision`에는 조회한 현재 차수를 입력합니다. 진행 중(`running`)은 0~99%, 성공(`succeeded`)은 100%와 실제 모델의 `--run-id`가 필요합니다. 실패(`failed`)와 취소(`cancelled`)는 마지막 진행률을 기록합니다. 종료 후에는 변경할 수 없습니다.
- [미리 발급한 Drive ID](https://developers.google.com/workspace/drive/api/guides/create-file)를 같은 차수에서 재사용해 중복 쓰기를 차단합니다. 시작 기록에 성공한 Worker만 학습을 실행해야 합니다. 충돌이나 통신 오류가 발생하면 먼저 `show`로 재조회하세요. 요청이 게시되지 않은 경우에만 같은 PC와 같은 `--job` ID로 등록을 재시도하세요.
- 새 작업은 예약한 ID로 폴더를 만들고 폴더 속성에 첫 요청 파일 ID를 보관합니다. 기존 형식의 요청도 조회·갱신할 수 있습니다. 웹·CLI·Worker를 함께 업데이트하세요.
- 같은 OAuth 앱이 생성한 동명 폴더가 여러 개면 내용이 있는 한 곳을 우선하며 모두 빈 경우에는 ID순으로 한 곳을 선택합니다. 여러 폴더에 내용이 있으면 기록 보존을 위해 중단합니다. 이 경우 관리자가 기존 기록과 PC 동기화 경로를 확인해야 합니다. 폴더를 임의로 삭제하거나 요청 파일을 옮기지 마세요.

- 60분 요청과 로컬 처리 기록은 예측 시간 필드를 생략해 기존 v1 형식을 유지합니다. 30·120분 요청은 작업 폴더에 `modutaJobs=3`을 표시하고 로컬에서는 `.worker-horizon-<키>.json`에 기록합니다. 구버전은 해당 요청을 건너뜁니다. 롤백 전에는 신규 접수를 중지하고 현재 버전에서 진행 중인 작업을 정리하세요. 확장 작업을 인수하려면 같은 PC와 Worker ID, 모델 경로에서 해당 버전을 다시 실행합니다. 이전 개발 버전이 v1 폴더에 예측 시간을 명시해 게시한 요청은 자동 변환하지 않으므로 해당 PC는 신버전을 유지합니다.

### 추정 0건 v2 원격 작업 배포 순서

웹은 대상 PC의 Worker 버전을 자동으로 확인하지 않습니다. 60분 요청도 추정 0건 v2 학습셋을 선택하면 구버전 Worker에서 실패할 수 있습니다.

1. 웹·CLI에서 새 요청 접수를 잠시 멈추고 기존 대기·실행 건을 처리한 뒤 Worker를 종료합니다.
2. 대상 PC마다 v2를 지원하는 동일한 배포 커밋으로 업데이트합니다. 아래 명령으로 의존성을 맞추고 기존 PC ID와 설정을 유지해 `--check` 후 Worker를 재시작합니다. 이 검사는 연결과 대기 건수만 확인합니다.
3. 웹과 요청 CLI도 같은 버전으로 업데이트합니다. 소규모 60분 v2 요청을 한 건 보내서 Worker의 학습과 결과 게시까지 확인한 뒤 전체 접수를 재개합니다. 업데이트하지 못한 PC에는 v2 요청을 보내지 않습니다.
4. 구버전 Worker에서 이미 실패로 끝난 요청은 업데이트 후 새 작업 ID로 등록합니다. 웹 접수 시 월별 `manifest.json`을 읽지 못하면 ID 예약 전에 중단됩니다. 이 경우 Drive 권한과 동기화 상태를 확인하고 명세를 다시 읽을 수 있을 때 접수합니다.

### PC Worker 실행

실행 PC에서 Worker를 켜면 웹과 CLI에서 등록한 학습 요청을 확인합니다. 요청과 상태는 Drive API로 처리하고 학습셋과 모델은 데스크톱용 Google Drive의 동기화 폴더를 사용합니다. 학습 중 요청 웹을 닫아도 Worker는 계속 실행됩니다.

1. **실행 PC**의 `.env`에 고유한 `MODUTA_WORKER_ID`를 하나 지정합니다. 예를 들어 데스크톱은 `desktop`, 노트북은 `laptop`으로 정하고 **서버**의 `MODUTA_WORKER_IDS`에 같은 이름을 등록합니다.
2. `MODUTA_DRIVE_ROOT`에는 그 PC에서 동기화한 `bike-ai` 경로를, `MODUTA_DRIVE_FOLDER_ID`에는 동일 폴더의 ID를 지정합니다. 동일한 Google OAuth 앱의 웹용 JSON을 `MODUTA_GOOGLE_CLIENT_FILE`로 지정하고 각 PC에서 `login --jobs`를 실행합니다. 인증 토큰과 MLflow DB는 PC별로 보관합니다. 웹 로그인은 Drive에 직접 쓰는 요청이나 CLI를 통제하지 않으므로 작업 폴더 쓰기 권한은 신뢰하는 팀원에게만 부여합니다.
3. 웹 전용 가상환경을 지정하지 않은 새 터미널에서 전체 학습 환경을 설치합니다. 아래 실행 방식 중 하나를 선택합니다.

```powershell
uv sync --locked --python 3.13
# 연결과 대기 건수만 확인
uv run --locked --env-file .env python -m ai_backend.drive.worker --check
# 최대 한 건 처리 후 종료
uv run --locked --env-file .env python -m ai_backend.drive.worker --once
# 30초 간격으로 계속 감시하고 요청 파일 동기화는 기본 10분까지 대기
uv run --locked --env-file .env python -m ai_backend.drive.worker --poll-seconds 30 --request-sync-timeout 600
```

- **시작** 시 이 PC의 가장 오래된 대기 요청부터 처리합니다. 연결 확인용 요청은 제외합니다. 동기화된 `request.json`과 API 요청이 일치하고, 로컬 학습 잠금과 Drive 시작 기록을 확보한 PC만 실행합니다. Worker가 처리할 요청을 CLI로 미리 실행 중으로 바꾸지 마세요.
- **요청 동기화**는 Worker가 대기열 첫 요청의 `request.json` 누락을 처음 확인한 시점부터 계산합니다. `--request-sync-timeout`은 초 단위이며 기본값은 600, 최솟값은 1입니다. 모델 폴더의 `.request-wait-*.json`에 요청 ID와 대기 시작 시각을 기록해 재시작 후에도 경과 시간을 유지합니다. 만료 시 파일이 도착했으면 정상 실행합니다. 여전히 없으면 해당 요청만 진행률 0%로 실패 사유를 기록하고 연속 실행에서는 다음 요청을 확인합니다.
- **Drive 연결 확인**이 필요하면 자동 실패를 보류합니다. `training_sets/`가 보이지 않거나, 해당 작업 폴더가 없고 뒤에도 API와 일치하는 요청 파일이 하나도 없는 경우입니다. 이때는 PC의 Drive 동기화 상태와 경로를 확인하세요. `--once`는 요청 대기 중에 한 번 조회하고 종료하므로 무인 운영에는 연속 실행을 사용합니다.
- **학습** 시 실행 시점의 Drive 체크섬을 실제 입력과 대조합니다. 선택한 구간의 전체 모델과 지표는 `data/models/model_c/<run_id>/`에, 실험은 로컬 MLflow에 기록합니다. 진행률은 주요 단계별로 표시됩니다.
- **공유 모델 경로**는 60분이면 `bike-ai/models/`, 30분이면 `bike-ai/models/horizon-30m/`, 120분이면 `bike-ai/models/horizon-120m-v2/`입니다. 각 경로 아래 `<알고리즘>/<run_id>/`에 모델을, `evaluations/<모델 식별자>/`에 재검증과 독립 테스트 결과를 저장합니다. 구버전에서 확장 모델을 부분 평가하지 않도록 기본 폴더에 복사하지 마세요. 기존 개발용 경로에 게시된 확장 모델은 원본 실행 폴더에서 새 버전으로 다시 게시하세요.
- **게시 확인**은 모든 예측 시간에 적용됩니다. Drive API에서 `run.json`, `artifacts/`의 전체 모델, `manifest.json`, `metrics.json`의 SHA-256이 모두 일치해야 완료 처리합니다. 99%에 머물면 PC의 Drive 동기화를 확인하세요.
- **복구** 시 같은 PC·ID·모델 경로를 사용합니다. `--once`에서 학습 결과의 동기화 확인이 기본 180초를 넘기면 종료 코드 2를 반환합니다. `--sync-timeout`으로 조정할 수 있습니다. 모델 폴더 아래 `.worker-*.json`은 진행 중인 작업의 로컬 기록입니다. 재시작 시 완성된 모델은 재학습 없이 게시를 이어가고 저장 전에 중단된 학습은 실패로 정리합니다. 실패한 학습은 새 요청으로 등록합니다.

### 학습 결과의 지역별 저장 위치

[지역별 경로 코드](../../src/ai_backend/features/regions.py)는 서울의 기존 위치를 유지합니다. 로컬에서는 용도별로 지정한 폴더 아래에 대전 폴더를 두고, 공유 Drive에서는 `bike-ai/regions/daejeon/` 아래에 용도별 폴더를 둡니다.

| 산출물 | 로컬 기본 루트 | 서울 Drive 경로 | 대전 Drive 경로 |
| --- | --- | --- | --- |
| 월별 학습셋 | `data/training_sets/` | `training_sets/` | `regions/daejeon/training_sets/` |
| 모델 | `data/models/model_c/` | `models/<알고리즘>/` | `regions/daejeon/models/<알고리즘>/` |
| 검증 결과 | 모델 루트 아래 `evaluations/<모델 식별자>/` | `models/evaluations/` | `regions/daejeon/models/evaluations/` |
| Optuna | `data/optuna/` | `tuning_studies/` | `regions/daejeon/tuning_studies/` |

예를 들어 대전 로컬 모델 경로는 `data/models/model_c/regions/daejeon/run-*/`입니다. Optuna의 SQLite는 로컬에 두고 완료한 Study만 Drive에 공유합니다. 공유할 지역은 모델·검증의 manifest와 Study의 지역 정보로 결정합니다. 지역 항목이 없는 기존 서울 기록은 그대로 읽습니다. 모델과 검증 결과를 다른 지역으로 복사해도 해당 지역의 목록에 표시되지 않습니다.

### 전국 자전거 원본의 지역별 이동

공유 Drive의 `bike-ai` 경로를 `$drive`에 지정합니다. 첫 명령은 이동할 파일 수와 경로, 수집 목록 변경 행 수를 보여줍니다. 두 번째 명령은 대전 원본을 `regions/daejeon/raw/bike/` 아래로 옮기고 `metadata/collection_manifest.csv`를 갱신합니다.

```powershell
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon
uv run --locked python -m ai_backend.preprocessing.migrate_regions --drive-root "$drive" --region daejeon --apply
```

전국 API에 저장된 지역을 한꺼번에 처리하려면 `--region daejeon`을 `--all`로 바꿉니다. 이 범위에는 `raw/bike/nationwide/`의 지자체별 일별 이용량과 대여소 스냅샷이 들어갑니다. 이동이 중단되면 같은 `--apply` 명령으로 이어갑니다. 이동 기록과 수집 목록의 백업은 Drive의 `metadata/`에 저장됩니다.

이동 전에 등록한 서울 사용자 피처는 기존 ID로 계속 사용합니다. 기존 위치에 파일이 없으면 새 지역 경로를 읽습니다. 이미 만든 학습셋도 이동한 입력의 체크섬이 기존 기록과 일치하면 워크플로우에서 재사용할 수 있습니다.

### 지역별 보유 데이터와 피처 목록 공유

각 PC에서 같은 버전의 플랫폼을 받은 뒤 **데이터 목록 및 생성 → 목록 새로고침**을 누르면 `bike-ai/regions/<지역>/config/catalog.json`을 다시 읽습니다. 서울과 대전은 각 지역의 기본 목록에 공유 설정을 적용합니다. 파일이 있는 자료는 한글 이름으로 묶이고 **지역별 피처 묶음**에서 입력 표와 출력 열을 확인할 수 있습니다.

- `sources`의 각 ID에 한글 `name`, 한 행의 `description`, `kind`(원본·정제), Drive 상대 경로 패턴 목록 `patterns`를 지정합니다. 기존 ID의 이름을 바꿔도 그 ID를 참조하는 묶음은 유지됩니다.
- `groups`의 각 ID에 한글 `label`, 입력 표 ID 목록 `sources`, 출력 열 목록 `columns`를 지정합니다. 목록은 모든 지역에서 볼 수 있습니다. 내장 피처와 입출력이 일치하면 서울 생성 화면의 표시 이름도 바뀝니다. 새 수치 표를 월별 생성에 결합하려면 **사용자 피처 만들기**에서 키·이용 가능 시각·열을 지정하세요. 해당 실행 정의는 같은 지역의 `config/custom_features/`에 저장됩니다. 대전 월별 모델 학습은 기존 지원 범위를 따릅니다.
- 기존 팀 설정을 유지하면서 최초 파일을 만들려면 아래 명령을 사용합니다. 다른 지역에는 그 지역의 자료 등록 TOML을 지정합니다. 생성 이후에는 공유 JSON을 편집하며, 월별 학습셋 manifest에 생성 시점의 카탈로그 SHA-256이 기록됩니다.

```powershell
uv run --locked python -m ai_backend.features.drive_catalog --drive-root "$drive" --region seoul --source-config "src/ai_backend/config/datasets.toml"
```

**국내 DEM 공유 범위**는 `dem.name`과 `dem.description`입니다. 국내 DEM 원본과 파생 자료는 공유하지 않습니다. NASA SRTM은 지역별 등록 경로와 전용 피처 `srtm_elevation`을 사용합니다. 다른 로컬 전용 자료가 섞이면 해당 결과 전체의 공유가 차단됩니다.

서울 SRTM 정제본에서 위도 등 일부 열만 사용자 피처로 선택해도 원본·정제본의 `manifest.json`과 Parquet 메타데이터에 표시된 `local_only`를 확인합니다. 하나라도 로컬 전용이면 생성된 월별 학습셋의 Drive 게시를 차단합니다. 이전 버전에서 사용자 피처로 SRTM을 사용한 학습셋은 공유 전에 입력 제한을 확인하고 다시 생성하세요.

- 학습셋을 게시할 때 입력 경로와 확장자(`.img`, `.dem`, `.dt0`~`.dt2`), 월별 manifest, 피처·정답 Parquet의 열과 메타데이터를 확인합니다.
- 학습·검증 월 중 하나라도 로컬 전용이면 모델 manifest와 Optuna Study에 `local_only: true`를 기록합니다. Study를 재개하거나 추천 설정을 복사해 다시 학습해도 이 제한이 유지됩니다.
- 재검증과 독립 테스트도 원본 모델 또는 평가 월이 로컬 전용이면 결과를 로컬에만 저장합니다. 평가 월의 manifest를 확인할 수 없는 경우에도 Drive 게시를 건너뜁니다.

## 원격 학습 요청 서버

### 학습 요청 서버

기존 로컬 대시보드와 별도로 [원격 요청 화면](http://127.0.0.1:8081)을 실행합니다. 서버는 Drive API로 서울 학습셋과 작업 상태를 조회하고 요청을 저장합니다. 로컬 학습기와 MLflow·Prefect를 로드하지 않습니다. **원격 웹**에서만 Google 로그인을 적용합니다.

1. 서버의 Drive 접근용으로 위의 `login --jobs`를 완료하거나 서버 전용 인증 정보를 설정합니다. 웹 로그인도 `MODUTA_GOOGLE_CLIENT_FILE`의 웹 클라이언트를 사용하며, 접속자에게는 `openid email`만 요청합니다.
2. `.env`에 `ALLOWED_EMAILS=member1@gmail.com,member2@example.org`처럼 Google 계정 이메일을 등록합니다. 빈 목록이나 잘못된 형식은 시작을 차단합니다. 변경 후 서버를 재시작합니다. Google OAuth 앱이 테스트 중이면 해당 계정도 Google의 테스트 사용자 목록에 등록합니다.
3. Google Cloud의 웹 클라이언트에 **접속 주소 + `/auth/google/callback`** 을 승인된 리디렉션 URI로 추가합니다. 기본 주소는 `http://127.0.0.1:8081/auth/google/callback`입니다. 기존 Drive 인증 주소를 쓰려면 `PORT=8080`으로 설정하고 로컬 대시보드와 Drive 로그인 명령이 8080을 사용하지 않을 때 실행합니다. 포트를 바꾸면 Google에 등록한 주소도 일치해야 합니다.
4. 실행 대상 PC의 ID를 `MODUTA_WORKER_IDS=desktop,laptop`처럼 등록하고 [Drive 작업 요청과 진행 상태](#drive-작업-요청과-진행-상태)의 `init`으로 각 PC 폴더를 준비합니다. 설정된 목록은 접속 상태를 나타내지 않습니다. 비워 두면 학습셋만 조회할 수 있습니다. 허용 계정은 등록된 모든 PC의 요청과 이력을 공유합니다. 로그인한 이메일이 `operator_id`로 Drive 요청 및 학습 기록에 남습니다.
5. 아래 명령을 프로젝트 루트에서 실행하고 Google 계정으로 로그인합니다. 로그인 세션은 한 웹 프로세스의 메모리에 8시간 유지됩니다. 상단 로그아웃 또는 재시작 시 무효화됩니다. 이미 등록된 학습 요청은 계속 처리됩니다.

Render에서는 로컬 `.env`가 자동 반영되지 않습니다. 서비스의 환경변수에 `ALLOWED_EMAILS`, `MODUTA_WORKER_IDS`, Drive 설정 및 `MODUTA_WEB_ORIGIN=https://서비스명.onrender.com`을 지정하고 Google에도 해당 HTTPS 콜백을 등록합니다. 이때만 서버가 외부 인터페이스에서 수신합니다. TLS는 프록시에서 종료하며, 웹 프로세스는 한 개로 운영합니다. `PORT`는 Render에서 할당합니다.

외부 이메일로 만든 Google 계정도 검증된 이메일이 목록에 일치하면 허용됩니다. [Google 안내](https://developers.google.com/identity/gsi/web/guides/verify-google-id-token)에 따라 Gmail·Google Workspace 외의 주소는 현재 소유자를 별도로 확인하고, 계정이 변경되면 허용 목록에서 삭제하세요.

```powershell
uv run --locked --env-file .env python -m ai_backend.ui.remote_dashboard
```

학습 라이브러리 없이 실행할 때는 별도 PowerShell 터미널에서 웹 전용 환경을 사용합니다.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-web'
$env:PYTHONPATH = 'src'
uv run --locked --only-group web --env-file .env python -m ai_backend.ui.remote_dashboard
```

- 피처 조합과 학습 월, 그 이후의 연속된 검증 월, 알고리즘을 선택합니다. 현재는 알고리즘 기본 설정을 사용합니다. 서버는 `training_sets/features-*/YYYY-MM/`에서 `manifest.json`, `features.parquet`, `targets.parquet`이 각각 하나씩 있고 비어 있지 않은지 확인합니다. 파일 내용과 체크섬 검증은 실제 학습 단계에서 필요합니다.
- **학습 요청 등록**은 지정한 PC의 대기열에 요청 한 건을 저장합니다. 전송 도중 응답이 끊기면 같은 화면에서 **같은 요청 다시 확인**을 눌러 동일 ID로 재시도합니다. 창을 닫았으면 이력부터 확인합니다. **이력 새로고침**으로 요청별 상태, 진행률, 최종 갱신 시각과 모델 ID를 볼 수 있습니다.
- 기존 로컬 대시보드의 **학습 시작**은 이 대기열을 거치지 않고 해당 PC에서 바로 실행됩니다.

## 정책 체크포인트와 재개

### 정책 저장과 재개

#### 업데이트 전후 정책 학습 이어가기

서울 E·F와 대전 E 모두 **마지막 저장을 만든 코드와 같은 판본**에서 이어서 학습하세요. [코드 해시](../../src/ai_backend/rebalancing/version.py)는 `src/ai_backend/rebalancing/` 아래 모든 Python 파일의 경로와 내용을 포함합니다. 서울 실적 조회만 변경해도 대전 실행의 해시가 달라질 수 있습니다. 같은 Git 브랜치나 장치만으로는 호환성을 판단할 수 없습니다.

1. **업데이트 전**에는 기존 환경에서 목표 단계까지 마치는 방법을 권장합니다. 도중에 멈추려면 **저장 후 중단**을 누르고 완료 표시를 기다리세요. 지역, 실행 ID, 저장 단계, 최종 목표, `git rev-parse HEAD` 결과와 미커밋 변경 여부를 기록합니다. 서버를 종료한 뒤 실행 폴더 전체를 별도의 로컬 위치에 보관하세요. 서울은 `data/rebalancing_runs/<run_id>/`, 대전은 `data/regions/daejeon/rebalancing_runs/<run_id>/`입니다.
2. **이미 업데이트했다면** 저장 당시 작업 폴더가 있으면 그곳을 사용하세요. 없다면 당시 커밋을 확인해 별도 작업 폴더에서 복원합니다. 아래 예시는 저장소 루트에서 실행합니다. 폴더 이름은 사용하지 않은 것을 고르세요. 커밋에 포함되지 않았던 학습 코드 변경도 원래대로 복원해야 합니다.

```powershell
$revision = Read-Host '저장 당시 Git 커밋'
git worktree add --detach ../moduta-rl-resume $revision
if ($LASTEXITCODE -ne 0) { throw '이전 작업 폴더 생성 실패' }
Set-Location ../moduta-rl-resume
uv sync --locked --group rl
uv run --no-sync python -c "from ai_backend.rebalancing.version import code_hash; print(code_hash())"
```

3. **판본과 입력을 대조**합니다. CUDA 환경은 해당 커밋에서 지원하는 `rl-cuda` 그룹을 사용하세요. 출력한 해시와 백업한 최신 완료 단계의 `manifest.json` 안 `spec.code_sha256`을 비교합니다. 해당 커밋에 `version.py`가 없으면 그 버전의 체크포인트 검사 절차를 따르세요. 해시가 다르면 재개하지 마세요. 해시가 같으면 백업한 실행 폴더 전체를 이전 작업 폴더의 동일한 상대 위치에 복사하고 기존 입력, 예측기, 모델 C 사용 시 동일 모델과 월별 학습셋을 준비합니다. 기존 명세·체크섬을 수정하거나 새 실행의 단계 폴더와 합치지 마세요.
4. **이전 환경에서 마무리**합니다. 다른 학습을 중지한 상태에서 해당 폴더에서 `uv run --no-sync python -m ai_backend.ui.dashboard`를 실행합니다. Drive를 연결하고 해당 지역의 **강화학습** 탭에서 복원한 ID를 선택하세요. 저장한 단계보다 큰 누적 목표를 입력해 **이어서 학습**을 누릅니다. 예를 들어 288단계 저장 후 1,440단계가 목표라면 1,440을 입력합니다. 마지막 단계의 `COMPLETE`와 화면의 누적 단계, 실행 ID가 일치하는지 확인한 뒤 결과는 그 판본의 기록으로 보존합니다.
5. **이전 환경을 복원할 수 없거나 재개 검사가 실패하면** 기존 기록을 그대로 보존하고 최신 환경의 **새 정책 학습**으로 별도 ID를 만드세요. 새 실행은 0단계부터 시작합니다. 이전 정책을 읽어 추론할 수 있어도 이어서 학습할 수 있다는 보장은 없습니다.

#### 체크포인트 생성과 검사

Python으로 체크포인트를 만들거나 재개할 때도 대시보드처럼 공유 Drive의 날짜표를 저장소 등록본과 대조합니다. `drive`에는 동기화된 `bike-ai` 루트를 지정합니다. 생략하면 환경변수 `MODUTA_DRIVE_ROOT`를 읽습니다. 기본 판본은 `v001`이며, `date_split`을 전달하면 해당 판본과 선택 당시 내용까지 확인합니다. 공유본이 없거나 다르면 학습을 중단합니다. 동기화와 판본을 확인한 뒤 다시 실행하세요.

[강화학습 탭 사용법](../platform/guide.md#서울-강화학습-관리)에서 E·F를 실행할 수 있습니다. 아래 Python 예제도 같은 로컬 폴더를 사용합니다. 화면에서 생성한 실행은 연속된 날짜, 하루 144단계, CPU 스레드 2개와 선택한 예측기를 사용합니다. 서울은 모의 센터 6곳, 대전은 1곳으로 시작합니다. 다른 조건의 Python 실행은 생성 당시의 코드와 설정으로 재개하세요.

프로젝트 루트에서 [Gymnasium 환경](../models/reinforcement.md#gymnasium-환경)의 `days`, `layout`, `build`를 준비합니다. 다음 예시는 E를 288단계까지 학습하고 새 환경에서 총 1,440단계까지 이어갑니다. F는 새 실행 ID와 `ActionSpace.JOINT`, `train_joint`를 사용합니다. 입력·예측기·매핑 판본은 실험에 맞게 정하고 외부 함수나 원본이 바뀌면 갱신합니다.

```python
import os
from pathlib import Path

import torch
from ai_backend.rebalancing.mileage_training import train_mileage
from ai_backend.rebalancing.policy_checkpoints import CheckpointRun, load_policy

torch.set_num_threads(2)
run = CheckpointRun(
    run_id="seoul-e-001", input_version="seoul-20250212-v1",
    predictor_version="past-avg-202502", mapping_version="mock-6-v1",
    drive=Path(os.environ["MODUTA_DRIVE_ROOT"]),
)
with RebalancingEnv(days, layout, build, space=ActionSpace.MILEAGE) as env:
    train_mileage(env, steps=288, seed=42, checkpoint=run)

# 프로세스를 다시 시작했다면 위와 같은 입력, 환경 설정과 run을 준비하고 여기부터 실행합니다.
with RebalancingEnv(days, layout, build, space=ActionSpace.MILEAGE) as env:
    model, reports = train_mileage(env, steps=1440, seed=42, checkpoint=run, resume=True)
    restored = load_policy(run.run_id, env=env)
    env.reset(seed=42)
    np.testing.assert_array_equal(model.predict(env.current), restored.predict(env.current))
```

- `steps`는 누적 목표입니다. 각 PPO 갱신을 저장한 다음 `on_update`를 호출합니다. 중간에 종료하면 마지막으로 저장된 갱신 이후의 수집부터 다시 합니다. 연속 실행과 비교할 때는 두 실행의 갱신 구간을 맞추세요. 예를 들어 기본 288단계 대신 100단계에서 한 번 학습을 끝내면 첫 갱신 크기가 달라집니다.
- `data/rebalancing_runs/<run_id>/step-000000288/`에 정책과 표준화 통계(`policy.pt`), Adam·난수·당일 행동(`resume.pt`), 설정·입력 해시·학습 기록(`manifest.json`), 명세의 SHA-256(`COMPLETE`)을 둡니다. 임시 디렉터리를 완성한 뒤 한 번에 이름을 바꿉니다. 실행 ID마다 한 프로세스만 학습하고 모든 파일을 로컬에 보관합니다.
- 재개할 때는 입력 판본, 학습 날짜별 운행·초기 상태와 센터 배정, 예측값과 예측기 판본, 학습 설정, 시드, 코드 해시, PyTorch 버전과 스레드 수를 대조합니다. 하루 도중에 저장했다면 같은 난수 상태에서 행동과 확정된 차량별 방문 순서를 재생합니다. 시간 초과로 대체 경로를 썼다면 그 결과도 복원합니다. 저장한 단계 다음부터 경로를 새로 계산합니다. 배차 기록이나 관측·센터 연결·행동 마스크가 일치하지 않으면 재개를 중단합니다.
- 추론은 `load_policy(run.run_id, step=288, env=env)`처럼 단계를 지정할 수 있습니다. 생략하면 최신 단계를 읽습니다. 환경을 함께 넘길 때는 학습 슬롯과 관측 열, 행동 형식이 같아야 합니다. 검증용 날짜까지 필요한 공휴일을 미리 설정하세요. 재개 파일은 추론에 쓰지 않습니다.
- **시뮬레이션 검증일에 대여소가 추가된 경우**에도 전체 스냅샷과 평가 대상은 유지합니다. E·F는 학습 목록에 없는 대여소에 마일리지를 제안하지 않고 트럭 배차는 FieldOps 규칙에 맡깁니다. 학습 중 목록 밖의 지점과 추론 중 미등록 센터는 여전히 거부합니다. 서울 API에 입력하는 검증 매핑은 모델의 학습 범위 안에서 준비합니다.
- 확인 명령은 `uv run --locked --group rl pytest -q tests/rebalancing/test_policy_checkpoints.py`입니다.

## 실시간 대여 이력의 누락 점검

#### 실시간 서울 대여이력

##### 수집기 롤백 전 점검과 인계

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

##### 실패 보고서와 보완 횟수 복원

전날 대여이력 보완본의 조회와 행 검증이 끝난 뒤 원본 폴더 생성·압축 저장·최종 파일 생성에 실패하면 해당 회차는 실패로 기록합니다. 이 경우 `retry_incomplete`를 남기고 보완 횟수를 차감하지 않습니다. 저장 권한과 여유 공간을 복구한 뒤 같은 수집일에 다시 실행하면 같은 보완 번호로 조회합니다. 원천 조회 자체가 실패하면 기존 재시도 한도를 적용합니다.

로컬에서 실패 보고서 저장이 실패해도 재시도를 모두 소진한 보완 번호는 상태 폴더의 `.local/`에 판본별로 기록합니다. 실행 자체는 실패로 끝나며 이 기록은 Drive에 게시하지 않습니다. 같은 수집일에 원본과 상태 폴더를 유지하고 새 요약 경로로 다시 실행하세요. 상태 기록까지 실패했다는 안내가 있으면 같은 번호가 재조회될 수 있으므로 직전 요약의 `failed_versions`와 대조하세요.

Actions는 부분 보정본이나 품질 확인 전인 보정본이 있으면 수집일(KST)의 `metadata/failures/rental_history/YYYY-MM-DD/*.json`과 `metadata/runs/rental_history/YYYY-MM-DD/*.json`을 `--prior` 아래에 내려받습니다. 전용 실패 보고서가 없으면 일반 실행 보고서의 `collection_summary`에서 같은 수집일과 판본의 소진 번호를 복원합니다. 로컬에서 동일한 복구를 하려면 같은 상대 경로를 유지하세요. 새 원본 폴더와 구분해 이전 보고서는 재게시하지 않습니다. 보고서 조회는 종류별 30초로 제한하며 일부만 받았을 때는 소진한 번호를 다시 조회할 수 있습니다. 새 시간대 수집은 계속합니다.

Drive에만 있는 보정본과 보완본은 `--immutable`로 게시한 경로를 판본으로 사용합니다. 같은 경로의 원본을 덮어쓰지 마세요. 로컬에 최초 보정본이 있으면 기존 파일 해시 기준을 유지합니다. 판본이 일치하고 재시도를 끝낸 실패만 같은 수집일에 복원합니다. 판본이 없는 구버전 실패 보고서만으로는 보완 횟수를 차감하지 않습니다.

`collection/rental_history.py`는 대여 시간별로 반복 조회합니다. 뒤 페이지가 `INFO-200`이면 첫 페이지를 한 번 재조회해 총건수를 확인합니다. 이미 읽은 행 수 이하로 줄었을 때만 앞선 거래를 보존하고 총건수 변동으로 기록합니다. 해당 페이지가 여전히 유효하거나 확인 요청이 실패하면 기존 시간대별 오류 처리와 재시도를 적용합니다. `preprocessing/rental_history_month.py`로 중복을 제거하고 대여·반납 최초 수신 시각을 각각 확인합니다. 건별 원본과 지연 보고서는 기존 과거 대여이력과 분리합니다. `collection/rental_backfill.py`와 수집 워크플로우의 조회 목록·게시 확인 순서를 함께 유지합니다. 회차 간 반납 충돌은 대여만 보존하고 월별 보고서에 집계합니다. 수집기를 배포하거나 되돌릴 때 [변환기와 Pages 호환성](#서울-대여이력-배포와-롤백-점검)을 확인합니다. 페이지 이동은 원본 수신 행 수, 월별 검증은 중복을 제거한 저장 건수를 기준으로 합니다. 같은 페이지의 단순 중복은 합치고, 앞 페이지에도 있던 거래는 새 페이지마다 한 번씩 `quality.cross_page_duplicates`로 집계합니다. 전체 건수가 같아도 페이지 간 중복은 누락 가능성이 있어 전날 보정본을 최대 두 번 보완합니다. 구버전의 전체 중복 건수만으로 페이지 간 중복을 추정하지 않습니다. 제외 사유는 고정 코드로만 집계하고 Pages에는 허용한 숫자 항목만 게시합니다. 수집 성공을 0건의 근거로 쓰지 않습니다. 반납 후에만 보이는 대여가 있을 수 있으므로 실시간 피처는 각 이벤트의 최초 수신 시각으로 제한하고 보정본의 정보를 과거로 소급하지 않습니다. 회차·월 경계와 중복 처리는 `tests/test_rental_history.py`, `tests/test_rental_history_month.py`에서 확인합니다.
