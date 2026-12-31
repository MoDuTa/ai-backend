# 모두타 AI 기술 문서

[저장소 소개](../README.md) · [로컬 실행](platform/guide.md) · [문서 갱신 규칙](../AGENTS.md)

**처음 실행할 때**는 가이드에서 대시보드를 열고 해당 지역의 한 달을 준비합니다. **모델을 비교할 때**는 실험 계획에서 표본과 기간을 먼저 정합니다. **서비스 연동을 바꿀 때**는 기능 명세, API 계약, 실제 응답 예시를 함께 확인합니다.

## 서울·대전 독립형 정책을 검토할 때

1. [설계 결정표와 관측 24열](models/reinforcement.md#설계-결정표)에서 마일리지 E0-A와 선택 확장인 트럭 T의 입력 경계를 확인합니다.
2. [시뮬레이션 조건](simulation/rebalancing.md#독립형-환경)과 [검증일](experiments/training-strategy.md#독립형-검증일)을 맞춘 뒤 [구현 순서](experiments/plan.md#커밋-순서)와 [비교·채택 기준](experiments/plan.md#독립형-정책-비교)을 확인합니다.
3. [분리 추론 API](inference/prediction-v2.md)는 24열 E0-A와 57열 T를 사용합니다. [공통 실행기와 판본](inference/architecture.md#분리-api-전환-작업)에서 기존 v1 26열 계약과 구분합니다.

## 무엇을 어디에 기록할까

| 분야 | 기준 문서 | 변경하는 시점 |
|---|---|---|
| 서비스 | [AI 서비스 기능](requirements/ai-service.md) | Prediction·Mileage·FieldOps와 역할 또는 인수 조건이 달라질 때 |
| 데이터 | [서울 따릉이](data/seoul.md) · [대전 타슈](data/daejeon.md) | 원천·수록 기간·정제 방식·피처 키·결측 처리 변경 |
| 모델 | [지도학습](models/supervised.md) · [강화학습](models/reinforcement.md) | 정답·알고리즘·관측·행동·보상·정규화 변경 |
| 시뮬레이션 | [재배치 엔진과 배차](simulation/rebalancing.md) | 시민 반응·원장·차량·재고 가정 변경 |
| 플랫폼 | [구조와 개발 기준](platform/architecture.md) · [실행 가이드](platform/guide.md) | 저장 경로·공유·재개·화면·명령 변경 |
| 평가 | [실험 및 평가 계획](experiments/plan.md) · [학습 전략과 월별 검증일](experiments/training-strategy.md) | 실험 전 비교군·기간·지표·판정 기준 확정 |
| 추론 | [서버 아키텍처](inference/architecture.md) · [API 명세](inference/api.md) · [OpenAPI](inference/openapi.json) · [예시](inference/examples.json) | 계약이나 배포 방식 변경 |
| 운영 | [모델 버전 이력](operations/model-versions.md) · [장애 대응](operations/runbook.md) | 승인·교체·롤백 또는 복구 절차 변경 |

후순위 대전 공동 정책 F를 재개할 때는 [결정 현황과 남은 협의](models/reinforcement.md#대전-f-결정-현황)를 먼저 확인합니다. 기존 E/F 이력과 현재 독립형 실험의 결과는 분리합니다.

## 평가 결과

| 지역 | 지도학습 | 재배치 정책 | 담당 |
|---|---|---|---|
| 서울 | [Q01~04와 수요·재고 검사](experiments/reports/seoul-supervised.md) | [서울 정책 평가와 기존 검증](experiments/reports/seoul-rl.md) | 파트장 |
| 대전 | [거래 표본과 예비 비교](experiments/reports/daejeon-supervised.md) | [대전 정책 평가와 초기 재고 민감도](experiments/reports/daejeon-rl.md) | 파트원 |

## 문서 판본과 효력

- 공통 기능은 AI팀이 함께 검토합니다. 같은 내용을 여러 파일에서 고치는 대신 기준 문서 한 곳을 바꾸고 링크로 연결합니다. 실험 전체 기록은 실행 ID로 조회합니다.
- 지도학습과 플랫폼은 [통합 전 develop](https://github.com/MoDuTa/ai-backend/tree/95a8ebaa1826fcb0ed7ca6f63505b0f404858310)을 기준으로 정리했습니다. 과거 보고서·폐기된 후보의 전체 원문은 이 Git 판본에서 확인할 수 있습니다.
- 강화학습은 2026-12-29 독립형 설계를 우선합니다. 2026-12-24 v1 연동 검토본과 기존 E/F의 [지역별 제약](models/reinforcement.md#구현-범위와-미결-사항)은 재현용으로 남깁니다. 운영 승인과 측정 결과를 별도로 확인합니다.
- 공개 수집 안내와 약관은 [website](../website/)에서 관리합니다. 원본·모델·인증 파일은 이 폴더에 저장하지 않습니다.

## E0-A 구현과 인수 확인

[학습 입력과 화면](platform/guide.md#독립-마일리지-실행) → [관측 및 행동](models/reinforcement.md#독립-마일리지-실행-경계) → [검증 및 재판정](experiments/plan.md#독립형-구현-검증과-인수) → [v2 계약](inference/api.md#독립형-정책-v2-구현-및-연동-확인) → [판본 전환·복구](operations/runbook.md#독립형-v2-추론-서버).

구현 범위는 마일리지 E0-A와 규칙 배차다. 독립 트럭 T는 별도 학습 후보이며 조합 평가와 운영 배포는 남아 있다. 지역별 보고서에서 합성 입력 검증과 실제 운영 성과를 구분한다.
