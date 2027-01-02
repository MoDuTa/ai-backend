# MoDuTa AI Backend

서울 **따릉이**와 대전 **타슈**의 대여·반납 수요를 예측하고 자전거 재배치 정책을 비교하는 모두타의 AI 백엔드입니다.

10분 간격의 기준 시각마다 대여소별 수요를 예측합니다. 현재 재고를 알면 **30분·60분·120분 뒤**의 재고도 추정할 수 있습니다. 시뮬레이션에서는 같은 날의 이용 요청에 서로 다른 정책을 적용해 대여·반납 실패가 얼마나 줄고 마일리지와 차량 운행 비용이 얼마나 드는지 비교합니다.

[기술 문서 목차](docs/README.md) · [근거 기록 규칙](docs/README.md#근거-기록-규칙) · [빠른 시작](#빠른-시작) · [서울 학습](docs/platform/guide.md#서울-따릉이-첫-실행) · [대전 학습](docs/platform/guide.md#대전-타슈-첫-실행) · [재배치 실험](docs/simulation/rebalancing.md) · [OR-Tools 배차 비교와 재개](docs/simulation/rebalancing.md#배차-전략-비교와-재개) · [기존 API 계약](docs/inference/api.md) · [분리 추론 서버와 Docker 실행](docs/inference/prediction-v2.md)

강화학습 탭은 서울·대전의 마일리지 정책 E0-A와 트럭 정책 T 학습을 지원합니다. 시뮬레이션 탭에서 두 모델을 고정해 여섯 정책 조합의 효과를 비교할 수 있습니다. [학습과 비교 실행](docs/platform/guide.md#여섯-정책-비교) · [구현과 검증 범위](docs/README.md#독립형-정책-구현과-인수-확인)

## 작동 방식

```mermaid
flowchart LR
    A[이용 이력과 날씨] --> B[월별 학습셋]
    B --> C[지역별 수요예측]
    C --> D[예상 재고]
    E[현재 재고] --> D
    D --> F[재배치 시뮬레이션]
    F --> G[이용 실패와 비용 비교]
```

| 기능 | 하는 일 |
| --- | --- |
| 데이터 준비 | 대여·반납 이력을 대여소별 10분 단위로 집계하고 날씨, 달력, 주변 대여소 정보를 결합합니다. |
| 수요예측 | 서울과 대전의 모델을 따로 학습하되, 각 지역에서는 여러 대여소를 함께 학습합니다. 120분 설정에서는 0~30분, 30~60분, 60~120분의 대여량과 반납량을 모델 6개로 나누어 예측합니다. |
| 실험 관리 | 같은 학습셋에서 피처와 알고리즘을 바꿔 비교하고, 설정을 튜닝한 뒤 별도 기간으로 성능을 확인합니다. |
| 재배치 정책 | 시민의 마일리지 참여와 트럭 개입에 따른 재고 변화를 모의합니다. |
| 추론 API | `POST /api/v1/tenants/{tenantId}/predict`로 지자체별 예측 요청과 응답을 검증합니다. [운영 서버 진입점](docs/inference/architecture.md#서버-실행-경로)은 지자체별 AI 전용 토큰 해시 설정이 필요합니다. 인증을 통과해도 모델이 준비되지 않은 지역은 503을 반환합니다. |

예를 들어 **08:00에 09:00 재고**를 구할 때는 현재 재고에 첫 두 구간의 예상 반납량을 더하고 예상 대여량을 뺍니다.

<details>
<summary>서울 120분 예측 모델 학습 화면 보기</summary>

![서울 지역 학습 데이터와 모델 6개를 선택하는 학습 관리 화면](docs/images/seoul/training.png)

</details>

## 빠른 시작

Python 3.13과 [uv](https://docs.astral.sh/uv/)를 준비하고 저장소 루트에서 실행합니다. `.env`가 처음이라면 [`.env.example`](.env.example)을 `.env`로 복사하고 `MODUTA_DRIVE_ROOT`에 이 PC에서 동기화한 공유 Drive의 `bike-ai` 경로를 입력합니다. 학습 기록에 실행자를 남기려면 `MODUTA_OPERATOR_ID`와 `MODUTA_OPERATOR_NAME`도 입력합니다.

```powershell
# 기본 실행
uv run --locked python -m ai_backend.ui.dashboard

# .env를 적용한 일반 실행
uv run --locked --env-file .env python -m ai_backend.ui.dashboard

# .env를 적용한 강화학습 CPU 실행
uv run --locked --env-file .env --group rl python -m ai_backend.ui.dashboard

# .env를 적용한 강화학습 NVIDIA GPU 실행
uv run --locked --env-file .env --group rl-cuda python -m ai_backend.ui.dashboard
```

[로컬 대시보드](http://127.0.0.1:8080)에서 지역을 선택합니다. Drive 경로는 **데이터 목록·생성**에서도 지정할 수 있습니다.

강화학습은 **강화학습 → 학습 장치**에서 **CPU** 또는 **GPU (NVIDIA CUDA)**를 직접 선택합니다. GPU 실행에는 CUDA 13.2 빌드를 지원하는 NVIDIA 드라이버가 필요합니다. CUDA를 사용할 수 없으면 GPU 학습은 시작 단계에서 오류를 표시합니다. GPU는 PPO 모델 학습에 쓰이며 데이터 준비와 시뮬레이션은 CPU도 사용합니다. [강화학습 장치와 확인 항목](docs/platform/guide.md#강화학습-장치와-확인-항목)

## 기술 스택

| 영역 | 주요 기술 |
| --- | --- |
| 데이터 처리·공유 | pandas, DuckDB, PyArrow, Parquet, Google Drive |
| 지도학습 | LightGBM, XGBoost, CatBoost, Random Forest(scikit-learn) |
| 실험 관리 | Prefect, Optuna, MLflow |
| 강화학습·배차 | Gymnasium, PyTorch, PPO, OR-Tools |
| 대시보드·API | NiceGUI, Apache ECharts, Leaflet, FastAPI, Uvicorn |

## 더 알아보기

- [서울 데이터](docs/data/seoul.md) · [대전 데이터](docs/data/daejeon.md) · [실험 계획](docs/experiments/plan.md) · [평가 결과](docs/README.md#평가-결과)
- [학습 플랫폼](docs/platform/architecture.md) · [지도학습](docs/models/supervised.md) · [강화학습](docs/models/reinforcement.md) · [추론 서버](docs/inference/architecture.md)
- [AI 작업 규칙](AGENTS.md) · [협업 규칙](https://github.com/MoDuTa/.github/blob/main/CONTRIBUTING.md)
