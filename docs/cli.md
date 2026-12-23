# 로컬 실행과 명령어 안내

[저장소 소개](../README.md) · [코드 위치](structure.md) · [개발 가이드](../AGENTS.md)

저장소 루트에서 Python 3.13과 uv를 사용합니다. 아래 PowerShell 예시에서 `$drive`는 `raw`와 `processed`를 포함한 **이 PC의** `bike-ai` 폴더 경로입니다.

## 대시보드

```powershell
uv sync --locked
uv run --locked python -m ai_backend.ui.dashboard
```

[로컬 화면](http://127.0.0.1:8080)을 엽니다. 다른 서비스가 8080을 사용 중이면 실행 명령 끝에 `--port 8081`을 붙입니다.

경로를 저장하려면 기존 `.env`를 유지하고 파일이 없을 때만 [.env.example](../.env.example)을 복사합니다. `MODUTA_DRIVE_ROOT`에 로컬 동기화 폴더를 지정한 다음 아래처럼 실행합니다. 인증 정보와 `.env`는 커밋하지 않습니다.

```powershell
uv run --locked --env-file .env python -m ai_backend.ui.dashboard
```

## 강화학습

CPU에서 정책을 학습하려면 선택 의존성 `rl`을 포함합니다. [지역별 실험 화면](rebalancing/dashboard.md)에서 학습일, 검증일과 예측기를 확인하세요.

```powershell
uv run --locked --group rl python -m ai_backend.ui.dashboard
```

## 작업별 명령

| 목적 | 문서 |
| --- | --- |
| 원본 수집과 누락 복구 | [자동 수집](collection.md) · [정제 및 복구](preprocessing.md) |
| 서울 자료 처리 | [서울 정제 명령](seoul/preprocessing-cli.md) · [학습 재현](seoul/cli-reference.md) |
| 대전 자료 처리 | [대전 정제 명령](daejeon/preprocessing-cli.md) · [학습 재현](daejeon/cli-reference.md) |
| 학습부터 검증까지 | [월별 생성](training/datasets.md) · [학습과 재개](training/models.md) · [튜닝과 워크플로우](training/workflows.md) · [평가](training/evaluation.md) |
| 원격 학습과 연동 | [Drive와 Worker](storage.md) · [요청 서버와 추론 API](deployment.md) |
| 시뮬레이션과 정책 비교 | [엔진과 실험 명령](rebalancing/README.md) · [API 대조](rebalancing/api-check.md) |

## 테스트

```powershell
uv run --locked pytest
uv run --locked --group rl pytest tests/rebalancing
```

변경 범위에 따라 [모듈별 테스트](../AGENTS.md#변경할-기능별-코드와-검증)를 선택합니다. 재현 명령은 입력 경로와 출력 위치를 확인한 후 실행하세요.
