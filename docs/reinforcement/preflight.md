# 강화학습 입력 사전 검사

서울·대전 학습과 하루 검증, 서울 일괄 실험에서 [사전 검사](../../src/ai_backend/rebalancing/evaluation/preflight.py)를 수행한다. 학습은 입력을 준비한 뒤 PPO를 시작한다. 일괄 실험은 한 날짜씩 같은 입력을 검사하고 그날의 모든 정책과 시드에 재사용한다. 최종 시험은 기존 사용 잠금을 획득한 뒤 당일 운행·재고를 읽는다.

## 기록 읽기

서울은 `data/rebalancing_preflight/`, 대전은 `data/regions/daejeon/rebalancing_preflight/`에 실행 시도마다 별도 JSON을 남긴다. `run_id`는 학습 ID, 재생 ID 또는 일괄 결과 ID다. 검사 기록은 로컬 전용이다.

1. `failure`가 있으면 먼저 전체 실패 사유를 확인한다. 날짜별 준비 전에 모델 검사가 중단되면 당일 자료는 미검사 상태다.
2. `dates[월]`에서 후보일·허용일·제외 사유·미검사일을 확인한다. `months[월][날짜]`에 입력 현황이 있다. 허용은 입력 검사 기준이며 학습 완료를 뜻하지 않는다. 실패한 날짜를 임의로 다른 날로 바꾸지 않는다.
3. `model_c`와 `model_missing`에서 모델 식별자와 부족한 근거를 확인한다. `normalization_days`는 현행 PPO가 통계에 사용하는 학습일 목록이다. 학습 전에는 예정 날짜에 해당한다.

| 상태 | 의미 |
| --- | --- |
| ready | 적용한 검사 통과 |
| warning | 개발용 근거·표본 부족 또는 전일 실적·인접 월 자료 확인 필요 |
| conflict | 기간 중복 또는 미래 근거 확인. 개발도 중단 |
| insufficient | 필수 표본·시각 증빙 또는 파일 부족으로 중단 |
| error / pending | 기타 입력 오류 / 아직 검사하지 않은 날짜 |

## P65 · 마감 근거

[기간 검사](../../src/ai_backend/rebalancing/evaluation/periods.py)는 KST 기준이다. 모델 C의 학습·검증·튜닝·재학습(`refit_months`)·피처 선정(`feature_selection_months`) 마지막 월보다 나중에 정책 학습을 시작한다. 22시의 120분 거래는 다음 자정을 포함하지 않는다. 자정 재고 정답과 22시 10분의 120분 거래는 다음 분할을 침범한다.

모델과 월별 피처의 `manifest.json`에서 아래 근거를 읽는다. 시각에는 UTC 오프셋을 쓴다. 서울·대전의 새 120분 모델 C는 학습과 검증이 끝날 때 실제 완료 시각 `period_evidence.artifact_available_at`과 시간 경계 필터를 통과한 마지막 거래 정답을 월·구간별로 저장한다. Optuna Study와 추천 설정에는 당시 사용한 학습·검증 경계가 이어진다. 기존 기록에 없던 값은 소급해 채우지 않는다.

- **모델**의 `period_evidence.available_at`은 회고 실험에서 해당 모델을 사용할 수 있었다는 별도 근거가 확인된 시각이다. 자동 기록한 실제 완료 시각이 관측 마감 이전이면 이를 가용성 근거로 쓴다. 과거 평가일보다 늦게 완료한 모델의 경우 실제 완료 기록만으로는 회고 본 실험을 통과하지 않는다.
- **정답 경계**의 `period_evidence.targets`에는 `partition`, `prediction_at`, `target_end`, `minutes`, `kind`(`transactions` 또는 `inventory`), `split_end`(배타적 마감)를 기록한다. 본 학습, 검증, Optuna 학습과 검증의 마지막 사용 월은 각각 120분 거래 근거를 확인한다.
- **추정 0건**을 쓴 분할에만 `include_estimated_zeros: true`와 가장 늦게 확인된 근거 `estimated_zero`를 담는다. `event_time`과 `available_at`을 확인하고 `estimation_method`가 `future_28d`인 경우에만 28일 대기를 검사한다. 날짜가 지났다는 사실만으로 증거가 확보됐다고 보지 않는다.
- **월별 피처**는 선택 열에 따라 `rental_profile`·`usual_pf`의 `end_exclusive`를 검사한다. `period_evidence["YYYY-MM-DD"]`에는 자료별·회차별 가장 늦은 근거를 배열로 담는다. `source`는 `weather`, `pressure`, `sd`, `od`, `dc` 중 하나다. `decision_at`을 생략할 수 있는 것은 자정부터 유효한 정적 이웃 관계뿐이다. 날씨는 발표 시각을 `available_at`으로 기록한다. 예시는 한 회차이며 하루 검사는 144회차 기준이다.

```json
{"source":"weather","decision_at":"2025-08-01T08:30:00+09:00","event_time":"2025-08-01T08:00:00+09:00","available_at":"2025-08-01T08:15:00+09:00"}
```

현재 실행은 회차 정각 기준이다. 2분 선행 마감은 검사 함수에서 자정과 08시 30분 사례로 확인하며 실제 관측 지연은 후속 작업이다. 본 실험은 모델 C 필수 근거가 부족하면 중단한다. 과거 평균은 기존 지역별 집계 기간 검사를 사용한다.

## P66 · 분모와 표본

- 서울 `measured.stations`는 자정 실측 대여소 수를 기준판 전체로 나눈다. 0대와 초과 거치도 포함한다. `measured.trips`는 당일 지역 내 출발 운행 중 양 끝의 자정 재고가 확인된 비율이다. 매핑 누락은 분모에 남기고 외부·이월·원본 오류는 뺀다. `unjudgeable`은 같은 분모의 판정 불가분이다. 대전은 `measured`가 null이며 `synthetic`에 모의 초기값 기준 수치를 둔다.
- `previous_hour`는 직전 60분 양방향 실적이 모두 있는 대여소 비율이다. `forecasts`는 초기 운영·재고·거치대 조건을 만족한 지점별 60분까지의 144회와 120분 전체 계획 12회를 구분한다. 실제 정책 적용률은 실행 후 별도로 측정한다.
- 분모 0은 null이다. 판정 가능한 당일 운행이나 전체 계획 예측이 한 건도 없으면 본 실험을 중단한다. 전일 실적 누락과 인접 월 미확보는 경고로 남긴다. 그 외 합격률 문턱은 이번 작업에서 정하지 않는다.

## P67 · 독립 시험 보호

[시험일 검사](../../src/ai_backend/rebalancing/evaluation/holdout.py)는 지역별 로컬 사용 원장, 정책 학습, 일괄 검증·시험, 재생과 팀이 전달한 제외일을 합친다. 충돌 시 날짜와 사용 목적을 표시한다. 준비 도중 실패했더라도 이미 열어 본 날짜와 시험 잠금을 지우지 않는다. 다른 PC에서 사용한 날짜는 자동 통합되지 않으므로 기존 제외일 입력으로 전달한다.
