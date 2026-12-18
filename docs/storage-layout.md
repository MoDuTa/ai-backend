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
