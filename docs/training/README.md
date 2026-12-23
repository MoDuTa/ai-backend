# 지도학습 실험 가이드

[저장소 소개](../../README.md) · [실행 명령](../cli.md)

[월별 학습셋 생성](datasets.md) → [모델 학습과 재개](models.md) → [검증과 독립 테스트](evaluation.md)

여러 설정을 비교할 때는 [피처 조합 비교](../../AGENTS.md#v3-피처-비교-빠른-시작)와 [튜닝·워크플로우](workflows.md)를 참고하세요. [공통 학습셋 명세](../unified-training-dataset.md)에서 입력과 정답의 판본을 확인할 수 있습니다.

## 서울·대전 월별 공통 학습셋

**데이터 목록·생성 → 기간 선택 → 월별 공통 학습셋**을 켜고 판본과 기간을 고릅니다. 입력 확인 후 월별 준비 상태를 보고 생성합니다. 선택 자료가 없는 달에도 같은 열을 저장합니다. **학습**에서 같은 지역·예측 시간·판본을 고른 뒤 학습 월과 검증 월을 바꾸면 보유율을 다시 계산합니다. **자동 선택**은 두 기간 모두 유효한 묶음만 사용합니다. 일부 결측과 검증 자료 없음은 **직접 선택**에서 확인하세요. 아래는 임시 입력을 준비한 경우의 60분 예시입니다.

~~~powershell
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --output-dir data/example-sets --region seoul --month 2024-05 --max-minutes 60 --unified-revision 1
uv run --locked python -m ai_backend.features.build_monthly_dataset --drive-root "$drive" --output-dir data/example-sets --region daejeon --month 2025-06 --max-minutes 60 --target-policy A --unified-revision 1
~~~

**공통 학습셋 v2**는 월마다 피처를 한 번 저장합니다. 학습·검증 월을 정한 뒤 서울은 **정답에 추정 0건 포함**을 켜면 T01에서 T02로 바뀝니다. 대전은 A가 기본입니다. B와 C는 같은 V4 정답을 읽고 C는 추정 칸이 있는 학습 구간에 가중치 0.5를 적용합니다. 정답을 고른 뒤 피처를 선택하세요. 근거가 부족한 월은 표시된 정제를 완료하고 같은 판본으로 기간 생성을 다시 실행하면 추정 정답만 추가됩니다.

일반 학습과 Optuna CLI의 공통 프로필에서는 서울은 `--target-policy T01` 또는 `--target-policy T02`, 대전은 `--target-policy A`, `B`, `C` 중 하나를 지정합니다. 워크플로우 CLI에서는 서울 T02에 `--include-estimated-zeros`, 대전은 `--target-policy B` 또는 `--target-policy C`를 사용합니다. 단일 정답 폴더는 저장된 기준으로만 읽습니다. 서로 다른 서울 정답의 모델은 Q04 공통 실측 표본으로 평가합니다.

기존 명시적 생성은 그대로 사용할 수 있습니다. 공통 생성 시 `--features`는 생략합니다. 워크플로우 CLI에서도 `--unified-revision`으로 판본을 정하고 `--training-features`로 이번 학습 범위를 정합니다. [판본 관리와 검증 예시](../unified-training-dataset.md)를 참고하세요.

팀원과 코딩 에이전트가 수집·정제·학습 작업을 이어갈 때는 [작업 가이드](../../AGENTS.md)를 참고하세요.

서울 모델 C를 인계받았다면 [서울 학습 인계 요약](../seoul/QUICKSTART.md)부터 읽으세요. [환경 준비](../seoul/README.md), [월별 생성](../seoul/04-dataset.md), [첫 학습](../seoul/05-training.md)을 따라 실행하고 [상세 테스트 명세](../../seoul-training-tests.md)에 케이스별 결과를 기록하세요.

대전 타슈 모델 C를 인계받았다면 [대전 학습 인계 요약](../daejeon/QUICKSTART.md)부터 읽으세요. [환경 준비](../daejeon/README.md), [월별 생성](../daejeon/04-dataset.md), [첫 학습](../daejeon/05-training.md)을 따라 실행하고 [실험 진행표](../daejeon/08-experiments.md)에 결과를 기록하세요.

강화학습과 재배치 시뮬레이터는 [설계 요약과 작업 순서](../reinforcement/README.md)에서 시작하세요. [구현 계획](../reinforcement/implementation-plan.md)에는 기존 코드의 재사용 범위와 커밋별 완료 기준이 있습니다. 현재 화면에서 실행할 수 있는 기능은 [지역별 실행 안내](../rebalancing/dashboard.md#재배치-실험의-지역-선택)를 참고하세요.

피처 조합의 폴더명이 추정 0건 접미사를 포함해 255바이트를 초과하면 정렬한 조합명에서 SHA-256 앞 32자리를 구해 `features-set_<ID>`로 줄입니다. 추정 0건 접미사는 유지합니다. 로컬 목록은 월별 `manifest.json`의 `feature_groups`로 조합을 확인하며 원격 화면에는 ID가 표시됩니다.

서울에서 피처를 선택해 생성하면 기상·강수형태에는 `-wx2`, 해면기압에는 `-pa1`을 조합명에 추가합니다. 두 정책을 함께 쓰면 `-wx2-pa1`이고 추정 0건 표시는 마지막에 붙습니다. 로컬과 Drive에서 같은 이름을 사용합니다. 이전 경로도 조회할 수 있으며 새 정책으로 실험하려면 새 조합으로 대상 월을 모두 생성하세요. 같은 버전의 다른 산출물은 자동 교체하지 않습니다.

## 실험 기록과 품질 확인

팀원은 각자 PC에서 NiceGUI를 실행하고 공유 Drive에서 같은 모델과 평가 결과를 조회합니다. 월별 학습셋 생성, 선택한 알고리즘으로 모델 학습, 저장 모델 재검증과 실행자 필터를 지원합니다. **워크플로우** 탭에서 이 과정을 한 번에 실행할 수 있습니다.

| 기능 | 화면과 기능 | 팀원이 확인할 내용 |
| --- | --- | --- |
| 1. 실행 기록 공유 | 로컬 MLflow에 학습과 재검증을 기록하고 실행별로 Drive에 게시합니다. | 실행자 필터와 모델 버전으로 각 PC에서 만든 기록을 찾아볼 수 있습니다. |
| 2. Drive 카탈로그와 학습셋 품질 | 공유 Drive에서 데이터 파일을 찾고, 등록된 피처와 준비된 S-DoT 월을 학습셋 생성에 연결합니다. | 월별 학습셋 ID와 입력 체크섬, Git 커밋, 피처 결측률, 정답별 확보율을 확인합니다. 학습 실행에도 같은 학습셋 ID를 기록합니다. |
| 3. 기준 모델 비교 | 서울 성능 검증 탭에서 현재 재고 유지, 평소 이용량, 모델 C를 비교합니다. | 동일한 대여소·정각에서 MAE, RMSE, 개선율과 표본 수를 확인합니다. |
| 4. 워크플로우 | Prefect로 정제 → 월별 학습셋 생성·품질 확인 → 선택한 월로 학습 → 저장 결과 검증·공유를 실행합니다. | 단계별 상태·소요 시간·오류를 확인하고 실패 원인을 해결한 뒤 **이어 실행**으로 완료된 산출물을 재사용합니다. |

실행자와 모두타 모델 버전은 MLflow의 `moduta.operator_id`와 `moduta.run_id` 태그에 기록합니다. `run.json`과 `artifacts/` 구성은 [MLflow 실행 내보내기 형식](https://github.com/mlflow/mlflow-export-import/blob/master/README_export_format.md)을 따릅니다.
