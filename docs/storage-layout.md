# 저장소 경로와 전환 기준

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

## 선택 순서와 운영 범위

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

이 단계는 저장소 접근과 경로 호환을 다룬다. 대전 원격 학습 활성화, 보관 대상 이동,
기존 실행 기록 일괄 변환, Drive 목록 캐시와 전체 파일 이전은 포함하지 않는다.


## v1 공유 형식과 롤백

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
