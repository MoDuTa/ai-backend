# 07 · 결과를 보고 다음 학습 설정 고르기

## 웹에서 이전 모델을 기준으로 한 번 더 실험하기

**성능 검증**에서 실행 ID와 모델 정보를 확인합니다. 이전 실행의 `manifest.json`에서 `training_settings`, `rounds`, `feature_columns`, `datasets`를 대조하고 **학습 → 사용자 정의**에 같은 설정을 입력합니다. 새 제목에는 바꾼 항목만 적고 실행 설명에 원본 실행 ID를 남깁니다.

## 1. 바꿀 수 있는 것과 고정할 것

- **고정** · 대전, 정답 C, 내부 ID v1, B v2, 예측 120분, 학습·검증 월, 평가 키와 시드입니다.
- **한 번에 하나 변경** · 손실함수 → 최근 이용량·이웃 피처 → 학습 기간 → 트리 복잡도 순으로 비교합니다.
- **판정** · 탐색에는 구간별 MAE 평균을 쓰되, 최종 선택 전에는 60분 누적 MAE와 거래가 있었던 행의 오차를 확인합니다. 30분과 120분도 함께 봅니다.

### 손실을 바꾸면 어떤 차이가 생기나

절대오차는 큰 오차 한 건의 영향을 덜 받습니다. 0건이 많은 자료에서는 예측도 0에 가까워질 수 있습니다. 제곱오차는 큰 실수에 더 큰 비용을 줍니다. 두 손실의 효과는 같은 43열과 같은 검증 키에서 확인하세요. 정답 C의 0.5는 학습 표본 가중치이며 손실함수와 별도입니다.

## 2. 결과에 따른 다음 행동

| 관찰 | 다음 한 번의 실험 |
|---|---|
| 전체 MAE는 좋지만 실제 이용 시 과소 예측 | M0와 L1을 비교하고 거래 발생 행의 평균 예측−실제도 확인 |
| 출퇴근에만 큰 오차 | M0에 최근 이용량만 더한 M2와 비교하고 수신 지연 확인 |
| 이웃 효과가 불명확 | M3·M4·M5를 각각 M0와 비교. 유효 이웃이 없는 행도 유지 |
| 학습은 개선되지만 검증 악화 | 잎 수를 줄이거나 최소 잎 표본을 늘리는 실험을 각각 수행 |
| 일부 달에서만 성능 저하 | 학습 설정 변경 전 원천 공백·격자 결측·기준판 변경 확인 |

## 3. 비교 시작값과 실제 설정표

아래 표는 [학습 설정](../../src/ai_backend/training/training_settings.py)과 [탐색 범위](../../src/ai_backend/training/tuning_space.py)를 확인할 때 쓰는 공통 참고표입니다. JSON은 추가 비교용 예시입니다. 48개 회귀 모델 실험에서 사용한 60회 설정은 [08 실험 진행표](08-experiments.md)에 있습니다.

### lightgbm · 120회로 시작

손실 기본값은 `regression_l1`이다. 선택 가능한 값은 `regression_l1`(절대오차 (MAE)), `regression`(제곱오차 (MSE)), `huber`(Huber), `poisson`(Poisson)이다.

```json
{
  "objective": "regression",
  "learning_rate": 0.05,
  "num_leaves": 63,
  "max_depth": 8,
  "min_data_in_leaf": 100,
  "feature_fraction": 0.8,
  "bagging_fraction": 0.8,
  "bagging_freq": 1,
  "seed": 42
}
```

| 설정 키 | 뜻 | 기본값 | 등록된 탐색 범위 | 적용 조건 |
|---|---|---:|---|---|
| `rounds` | 모델별 학습 반복 횟수 | 120 | 100 ~ 1500 | 공통 |
| `seed` | 난수 시드 | 42 | — | 공통 |
| `num_threads` | 학습에 사용할 스레드 수 | 4 | — | 공통 |
| `learning_rate` | 학습률 | 0.1 | 0.01 ~ 0.2 | 공통 |
| `num_leaves` | 트리당 최대 잎 수 | 31 | 15 ~ 127 | 공통 |
| `max_depth` | 트리 최대 깊이 (0 이하는 무제한) | -1 | 3 ~ 12 | 공통 |
| `min_data_in_leaf` | 잎 하나에 필요한 최소 표본 수 | 20 | 5 ~ 100 | 공통 |
| `min_gain_to_split` | 분할에 필요한 최소 이득 | 0 | 0 ~ 1 | 공통 |
| `bagging_fraction` | 행 샘플링 비율 | 1 | 0.5 ~ 1 | 공통 |
| `bagging_freq` | 행 샘플링 주기 (0은 끔) | 0 | 1 ~ 10 | 공통 |
| `feature_fraction` | 트리마다 사용할 피처 비율 | 1 | 0.5 ~ 1 | 공통 |
| `lambda_l1` | L1 정규화 강도 | 0 | 0 ~ 10 | 공통 |
| `lambda_l2` | L2 정규화 강도 | 0 | 0 ~ 10 | 공통 |
| `max_bin` | 피처를 나눌 최대 구간 수 | 255 | 31 ~ 255 | 공통 |
| `alpha` | Huber 손실 전환점 | 0.9 | 0.1 ~ 2 | `huber` |
| `poisson_max_delta_step` | Poisson 최적화 안정화 계수 | 0.7 | 0.1 ~ 2 | `poisson` |

- 고정 설정 · `metric=mae`, `force_col_wise=true`, `verbosity=-1`
- `bagging_fraction`을 0.8로 낮춰도 `bagging_freq=0`이면 행 샘플링이 꺼져 있다. 이 예시에서는 1로 둔다. 깊이가 양수일 때 잎 수는 2의 깊이 제곱 이하에서 시작한다.

### xgboost · 120회로 시작

손실 기본값은 `reg:squarederror`이다. 선택 가능한 값은 `reg:squarederror`(제곱오차 (MSE)), `reg:absoluteerror`(절대오차 (MAE)), `reg:pseudohubererror`(Pseudo-Huber), `count:poisson`(Poisson)이다.

```json
{
  "objective": "reg:squarederror",
  "learning_rate": 0.05,
  "max_depth": 8,
  "min_child_weight": 5,
  "subsample": 0.8,
  "colsample_bytree": 0.8,
  "reg_lambda": 1,
  "seed": 42
}
```

| 설정 키 | 뜻 | 기본값 | 등록된 탐색 범위 | 적용 조건 |
|---|---|---:|---|---|
| `rounds` | 모델별 학습 반복 횟수 | 120 | 100 ~ 1500 | 공통 |
| `seed` | 난수 시드 | 42 | — | 공통 |
| `nthread` | 학습에 사용할 스레드 수 | 4 | — | 공통 |
| `learning_rate` | 학습률 | 0.3 | 0.01 ~ 0.2 | 공통 |
| `max_depth` | 트리 최대 깊이 (0은 무제한) | 6 | 3 ~ 12 | 공통 |
| `min_child_weight` | 자식 노드의 최소 헤시안 합 | 1 | 0.1 ~ 10 | 공통 |
| `gamma` | 분할에 필요한 최소 손실 감소량 | 0 | 0 ~ 5 | 공통 |
| `subsample` | 행 샘플링 비율 | 1 | 0.5 ~ 1 | 공통 |
| `colsample_bytree` | 트리마다 사용할 피처 비율 | 1 | 0.5 ~ 1 | 공통 |
| `reg_alpha` | L1 정규화 강도 | 0 | 0 ~ 10 | 공통 |
| `reg_lambda` | L2 정규화 강도 | 1 | 0 ~ 10 | 공통 |
| `max_bin` | 히스토그램 최대 구간 수 | 256 | 32 ~ 256 | 공통 |
| `max_leaves` | 트리당 최대 잎 수 (0은 무제한) | 0 | 15 ~ 127 | 공통 |
| `huber_slope` | Pseudo-Huber 손실 전환점 | 1 | 0.1 ~ 2 | `reg:pseudohubererror` |
| `max_delta_step` | Poisson 잎 가중치 갱신 한도 | 0.7 | 0.1 ~ 2 | `count:poisson` |

- `grow_policy` 선택지 · `depthwise`, `lossguide`
- 고정 설정 · `eval_metric=mae`, `tree_method=hist`, `device=cpu`, `booster=gbtree`
- CPU hist 방식이다. `min_child_weight`는 분할할 자식 노드가 확보해야 하는 가중치 기준이다. LightGBM의 최소 행 수와 숫자를 직접 맞추지 않는다.

### catboost · 120회로 시작

손실 기본값은 `RMSE`이다. 선택 가능한 값은 `RMSE`(제곱오차 (RMSE)), `MAE`(절대오차 (MAE)), `Huber`(Huber), `Poisson`(Poisson)이다.

```json
{
  "objective": "RMSE",
  "learning_rate": 0.05,
  "depth": 6,
  "l2_leaf_reg": 5,
  "random_strength": 1,
  "random_seed": 42
}
```

| 설정 키 | 뜻 | 기본값 | 등록된 탐색 범위 | 적용 조건 |
|---|---|---:|---|---|
| `rounds` | 모델별 학습 반복 횟수 | 120 | 100 ~ 1500 | 공통 |
| `thread_count` | 학습에 사용할 스레드 수 | 4 | — | 공통 |
| `random_seed` | 난수 시드 | 42 | — | 공통 |
| `learning_rate` | 학습률 | 0.05 | 0.01 ~ 0.2 | 공통 |
| `depth` | 트리 최대 깊이 | 6 | 4 ~ 10 | 공통 |
| `l2_leaf_reg` | L2 정규화 강도 | 3 | 1 ~ 10 | 공통 |
| `random_strength` | 분할 점수의 무작위성 | 1 | 0 ~ 5 | 공통 |
| `delta` | Huber 손실 전환점 | 1 | 0.1 ~ 2 | `Huber` |
| `bagging_temperature` | Bayesian Bootstrap 가중치의 무작위성 | 1 | 0 ~ 5 | `bootstrap_type` = Bayesian |
| `subsample` | 행 샘플링 비율 | 0.8 | 0.5 ~ 1 | `bootstrap_type` = Bernoulli 또는 MVS |

- `bootstrap_type` 선택지 · `Bayesian`, `Bernoulli`, `MVS`, `No`
- `grow_policy` 선택지 · `SymmetricTree`, `Depthwise`, `Lossguide`
- `boosting_type` 선택지 · `Plain`, `Ordered`
- 고정 설정 · `task_type=CPU`, `allow_writing_files=false`, `allow_const_label=true`, `verbose=false`, `use_best_model=false`, `eval_metric=MAE`
- `Ordered`를 쓸 때는 `grow_policy=SymmetricTree`로 맞춘다. Bayesian은 `bagging_temperature`, Bernoulli와 MVS는 `subsample`을 확인한다. 실제 저장 설정에서는 `loss_function`도 확인한다.

### random_forest · 100회로 시작

손실 기본값은 `squared_error`이다. 선택 가능한 값은 `squared_error`(제곱오차 (MSE)), `absolute_error`(절대오차 (MAE))이다.

```json
{
  "objective": "squared_error",
  "max_depth": 16,
  "min_samples_leaf": 50,
  "max_features": 0.7,
  "max_samples": 0.5,
  "random_state": 42
}
```

| 설정 키 | 뜻 | 기본값 | 등록된 탐색 범위 | 적용 조건 |
|---|---|---:|---|---|
| `rounds` | 트리 개수 | 100 | 50 ~ 300 | 공통 |
| `max_depth` | 트리 최대 깊이 | 12 | 6 ~ 16 | 공통 |
| `min_samples_leaf` | 잎 노드의 최소 표본 수 | 30 | 5 ~ 100 | 공통 |
| `max_features` | 분할 시 고려할 피처 비율 | 0.7 | 0.3 ~ 1 | 공통 |
| `max_samples` | 트리별 복원 추출 비율 | 0.2 | 0.05 ~ 0.5 | 공통 |
| `random_state` | 난수 시드 | 42 | — | 공통 |
| `n_jobs` | 동시에 학습할 트리 수 | 2 | — | 공통 |

- 고정 설정 · `bootstrap=true`
- 나무를 독립적으로 학습해 평균한다. `rounds`가 트리 수다. 학습률을 주지 않는다. 메모리가 빠듯하면 `max_samples`와 병렬 작업 수, 깊이부터 확인한다.

## 4. 웹에서 손실함수 하나만 바꿔 보기

모델별 반복 60회, 학습률 0.08, 잎 31개, 최소 표본 40, 최대 구간 수 127, 시드 42로 맞춥니다. 첫 실행은 `regression`, 두 번째는 `regression_l1`을 선택합니다. **실제 적용 설정**을 펼쳐 두 실행의 차이를 확인하세요. 이전 예비 실험은 표본 추출과 별도 인코딩을 사용해 웹 전체 학습과 값이 다를 수 있습니다.

## 5. Optuna를 사용하는 시점

입력과 정답 기준을 확정한 뒤 **Optuna 자동 튜닝**에서 작은 횟수로 시작합니다. 탐색·추천 설정 재학습에 사용한 월을 기록하고 2026년 상반기는 남겨 둡니다. 같은 검증 월에서 기본 설정과 후보를 비교한 뒤 설정을 고정하고, **성능 검증 → 독립 테스트**에서 이후 월로 평가합니다.

[이전](06-evaluation.md) · [시작 안내](README.md) · [다음](08-experiments.md)
