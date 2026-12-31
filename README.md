# MoDuTa AI Backend

서울 **따릉이**와 대전 **타슈**의 대여·반납 수요를 예측하고 자전거 재배치 정책을 비교하는 모두타의 AI 백엔드입니다.

10분 간격의 기준 시각마다 대여소별 수요를 예측합니다. 현재 재고를 알면 **30분·60분·120분 뒤**의 재고도 추정할 수 있습니다. 시뮬레이션에서는 같은 날의 이용 요청에 서로 다른 정책을 적용해 대여·반납 실패가 얼마나 줄고 마일리지와 차량 운행 비용이 얼마나 드는지 비교합니다.

[기술 문서 목차](docs/README.md) · [근거 기록 규칙](docs/README.md#근거-기록-규칙) · [빠른 시작](#빠른-시작) · [서울 학습](docs/platform/guide.md#서울-따릉이-첫-실행) · [대전 학습](docs/platform/guide.md#대전-타슈-첫-실행) · [재배치 실험](docs/simulation/rebalancing.md) · [OR-Tools 배차 비교와 재개](docs/simulation/rebalancing.md#배차-전략-비교와-재개) · [기존 API 계약](docs/inference/api.md) · [분리 추론 서버와 Docker 실행](docs/inference/prediction-v2.md)

서울·대전의 **강화학습** 탭에서 [마일리지 E0-A](docs/platform/guide.md#독립-마일리지-실행)와 [트럭 T](docs/platform/guide.md#독립-트럭-t-학습)를 각각 학습할 수 있습니다. E0-A는 24열을 입력받아 마일리지를 제안합니다. 구 26열 모델은 새로 학습해야 합니다. [표준화 통계 사전 계산과 Drive 공유](docs/platform/guide.md#강화학습-표준화-통계-재사용)를 사용하면 같은 학습일과 입력으로 다시 실험할 때 통계 계산을 건너뜁니다. T는 정기 배차 시점에 개입률을 선택하고 FieldOps가 차량과 경로를 정합니다.

E0-A 단독 학습에서는 지자체 월 예산 제한을 해제하고 개인 한도는 유지합니다. **월 예산표**는 T 학습, 규칙 C 판정표 보정과 제한 예산 비교에 필요합니다. 14일 비교 화면은 선택한 E0-A의 학습 배차 조건으로 무지급 B·규칙 C·E0-A를 평가합니다. 두 지역에서 합성 입력으로 연결을 확인했습니다. [T 조합 비교](docs/experiments/plan.md#독립형-정책-비교), 실자료 정책 평가와 운영 승인은 별도 단계입니다.

**다음 정책 실험**은 [서울·대전 E0-A](docs/models/reinforcement.md#설계-결정표)입니다. 같은 차량과 배차 규칙에서 마일리지 지급 방식을 바꿔 시민의 이용 실패와 운영 부담을 비교합니다. [트럭 T 추가 검증](docs/experiments/plan.md#독립형-정책-비교)은 선택 단계입니다. [E0-A 학습과 14일 비교](docs/platform/guide.md#독립-마일리지-실행)는 두 지역에서 합성 입력으로 검증했습니다. 실자료 평가와 운영 승인은 남아 있습니다. 서울·대전에서 [독립 트럭 T 학습](docs/platform/guide.md#독립-트럭-t-학습)도 지원합니다. [14일 정책 조합 비교](docs/platform/guide.md#여섯-정책-비교)는 두 모델을 고정해 서울 편성별·두 지역 시민 반응별 효과를 분석합니다. T의 운영 배포는 후속 작업입니다.

시뮬레이션의 [운영 자원 실험 조건](docs/platform/guide.md#운영-자원-실험-조건)에서 서울의 차량 편성과 두 지역의 시민 수락 확률을 조절해 저장한 모델을 검증할 수 있습니다. 진단 결과는 공식 정책 채택에서 제외합니다.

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
| 재배치 정책 | 마일리지 지급에 따른 이용자 행동을 모의합니다. 서울에서는 트럭 개입률까지 정하는 강화학습 정책도 비교합니다. |
| 추론 API | `POST /api/v1/tenants/{tenantId}/predict`로 지자체별 예측 요청과 응답을 검증합니다. [운영 서버 진입점](docs/inference/architecture.md#서버-실행-경로)은 지자체별 AI 전용 토큰 해시 설정이 필요합니다. 인증을 통과해도 모델이 준비되지 않은 지역은 503을 반환합니다. |

예를 들어 **08:00에 09:00 재고**를 구할 때는 현재 재고에 첫 두 구간의 예상 반납량을 더하고 예상 대여량을 뺍니다.

<details>
<summary>서울 120분 예측 모델 학습 화면 보기</summary>

![서울 지역 학습 데이터와 모델 6개를 선택하는 학습 관리 화면](docs/images/seoul/training.png)

</details>

## 빠른 시작

Python 3.13과 [uv](https://docs.astral.sh/uv/)를 준비하고 저장소 루트에서 실행합니다.

```bash
uv run --locked python -m ai_backend.ui.dashboard
```

[로컬 대시보드](http://127.0.0.1:8080)에서 지역을 선택합니다. 실자료로 학습하려면 **데이터 목록·생성**에서 공유 Google Drive의 `bike-ai` 폴더를 지정하고 월별 입력 상태를 확인하세요. 강화학습에는 [추가 실행 환경](docs/platform/guide.md#강화학습)이 필요합니다.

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
