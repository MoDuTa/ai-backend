# 모듈과 데이터 흐름

[저장소 소개](../README.md) · [실행 명령](cli.md)

[소스 코드](../src/ai_backend/) · [모듈별 테스트](../AGENTS.md#변경할-기능별-코드와-검증) · [데이터 저장 구조](storage-layout.md)

## 폴더 구조

[저장소 경로와 전환 기준](storage-layout.md)에서 기존 서울 경로와 지역별 경로의 대응 관계를 확인할 수 있습니다. `--drive-root`와 `MODUTA_DRIVE_ROOT`에는 두 구조 모두 **bike-ai 루트**를 지정하세요. 별도 폴더 이동 없이 기존 환경을 그대로 사용할 수 있습니다.

| 모듈 | 담당 기능 |
| --- | --- |
| [collection](../src/ai_backend/collection/) · [preprocessing](../src/ai_backend/preprocessing/) | 원본 수집, 누락 확인과 지역별 정제 |
| [config](../src/ai_backend/config/) · [features](../src/ai_backend/features/) | 데이터 카탈로그, 피처 조합과 월별 학습셋 |
| [training](../src/ai_backend/training/) · [flows](../src/ai_backend/flows/) | 정답 생성, 모델 학습·튜닝·평가, 실행 순서와 재시도 |
| [rebalancing](../src/ai_backend/rebalancing/) | 서울·대전 입력 변환, 재배치 엔진, 마일리지 정책 학습과 차량 배차 |
| [simulation](../src/ai_backend/simulation/) | 이용 이력 재생과 정책 비교 |
| [api](../src/ai_backend/api/) | 지자체 요청 검증과 서울 지정일 추론 |
| [ui](../src/ai_backend/ui/) | 로컬 관리 화면과 원격 요청 화면 |
| [core](../src/ai_backend/core/) · [storage](../src/ai_backend/storage/) · [drive](../src/ai_backend/drive/) | 지역별 경로 설정, 파일 공유, 원격 학습 요청과 PC Worker |

지역 차이는 [서울 입력](../src/ai_backend/rebalancing/adapters/seoul.py)과 [대전 입력](../src/ai_backend/rebalancing/adapters/daejeon.py)에서 확인하세요. 모듈별 [테스트](../tests/)와 [자동 검사](../.github/workflows/)는 저장소 루트에서 찾을 수 있습니다.

## 정제부터 추론까지

1. `preprocessing/`에서 대여·반납 실적, 정각 실측 재고, 교통 승하차 및 문화행사 자료를 정리합니다.
2. `features/`에서 0건과 결측을 구분하고 예측 기준 시각 이전 기록으로 평균 대여·반납량을 계산합니다. 월별 학습셋 생성에서는 달력·공휴일, 날씨, 주변 교통·행사·유동인구 정보를 선택해 대여소와 기준 시각에 연결합니다.
3. `training/`에서 LightGBM·XGBoost·CatBoost·Random Forest 중 하나로 예측 구간마다 대여와 반납 모델을 각각 학습합니다. 최대 60분이면 4개, 120분이면 6개입니다. 현재 재고에 누적 예상 반납량을 더하고 누적 예상 대여량을 뺍니다. 정각 기준 60분·120분 예측은 시작·종료 실측 재고가 있을 때 평가합니다.
4. `api/`는 [지자체 통합 API 계약](deployment.md#지자체-통합-api-계약)을 검증하고 지정일의 저장 모델과 피처로 [서울 전체 계획](deployment.md#서울-full_plan-로컬-검증)과 [트럭 목표 갱신](deployment.md#truck_targets-요청)을 처리합니다. 실시간 피처 생성과 10분 주기 호출은 별도입니다.

모델 C의 구간과 대여·반납 정답 열 순서는 [prediction_horizons.py](../src/ai_backend/training/prediction_horizons.py)에서 정의합니다. 월별 생성과 학습, 평가, 공유에서 같은 예측 구성을 사용합니다. 새 웹 화면은 **120분 · 모델 6개**로 시작합니다. 0~30분, 30~60분, 60~120분 구간별로 대여량과 반납량을 각각 예측합니다. 60분을 선택하면 앞 두 구간만 사용합니다.
