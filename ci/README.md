# 추론 API 이미지 검증과 발행

## 로컬 검증

[API 검증 범위](../docs/rebalancing/api-check.md)를 유지한다. [Dockerfile.api](../Dockerfile.api)의 average와 models는 각각 따로 빌드하는 서울 로컬 검증용이다. 타깃마다 비루트 사용자, 8000번 포트, 루프백 기본 진입점과 네트워크를 끈 상태의 --help를 확인한다. 포트 공개, 모델·실제 입력·Drive 연결은 없다. 기존 Compose 격리 검사는 core에서 실행한다. AI팀이 운영 가능 여부와 키를 승인한 타깃만 요청한다. 마지막 빌드 결과를 자동으로 선택하지 않는다. 운영 연결 전 별도의 호출자 인증과 접근 범위 검토가 필요하다.

```bash
uv sync --locked --python 3.13 --group rl
uv run --no-sync ruff check .
uv build
uv run --no-sync pytest
```

CI에서는 동일한 테스트를 core, ui, workflow로 나눈다. 세 그룹의 CI / quality 집계와 CI / Inference Docker가 모두 성공해야 발행할 수 있다. macOS에서 임시 경로 별칭으로 비교가 실패하면 실경로를 사용하고, 별도 테스트 상태 경로를 지정해 다른 합성 시험과 잠금을 분리한다.

Docker가 linux/amd64를 지원해야 한다. 검사 스크립트에는 Python 3.11 이상과 표준 YAML 라이브러리가 있는 Ruby가 필요하다. 저장소 최상위의 깨끗한 체크아웃에서 실행한다.

```bash
python3 -B ci/checks.py
GITHUB_SHA="$(git rev-parse HEAD)" PREPARE_ECR=false python3 -B ci/images.py
```

[빌드 스크립트](images.py)는 [대상 목록](project.py)을 모두 검사한다. [OCI 변환](oci.py)은 실행을 확인한 이미지 ID에서 설정과 레이어를 추적한다. Docker 인덱스에 증명 자료가 있으면 linux/amd64 이미지 한 개를 선택한다. 각 레이어의 해시와 이미지의 커밋·대상·플랫폼을 대조한다. 로그의 digest는 전송할 OCI 매니페스트의 SHA-256이다.

## 승인과 실행

[워크플로](../.github/workflows/ci.yml)의 발행은 기본으로 꺼져 있다. PR, 포크, develop, 태그, 수동 실행은 발행하지 않는다. 원본 저장소에서 보호된 main에 반영한 Push의 전체 SHA를 다시 빌드한다. 검증 Job에는 OIDC 권한이 없다. [모의 검사](checks.py)는 외부 명령을 대체하며 가상 승인값은 운영 허가로 사용할 수 없다.

1. 서비스 담당자와 인프라 담당자가 대상과 키를 정하고 [인프라 승인 절차](https://github.com/MoDuTa/infra/blob/8d0600fd88c1b5d65214a40e4efb505b9808fed2/terraform/modules/github-oidc-ecr/README.md)에 따라 독립 승인표, Terraform 발행 요청, 불변 ECR 저장소, 발행 역할 출력의 계정·ARN을 대조한다. 이 워크플로는 Terraform 상태나 다른 저장소에 접근하지 않는다.
2. 별도 PR로 [승인표](ecr-approval.json)의 repository를 유지하고 account_id에 승인된 12자리 계정 문자열을 등록한다. targets는 빌드 대상명을 키로, 해당 저장소의 승인된 ECR 서비스 키를 값으로 둔다. 한 키는 한 대상에만 허용한다. 빈 승인표에서는 발행할 수 없다.
3. 저장소 관리자가 Terraform 출력과 일치하는 ECR_ACCOUNT_ID와 ECR_ROLE_ARN, 발행할 **빌드 대상 이름**의 JSON 배열 ECR_PUBLISH_TARGETS를 저장소 변수로 등록한다. 예를 들어 `["average"]`는 형식 예시다. 저장소명이나 타깃 이름에서 운영 키를 유추하지 않는다. 역할은 `moduta-demo-github-ecr-ai-backend` 하나이며 경로는 서울 리전 `moduta/demo/<승인 키>`로 제한한다.
4. 조직 ID 356139991, 저장소 ID 1471369359, audience `sts.amazonaws.com`과 subject `repo:MoDuTa@356139991/ai-backend@1471369359:ref:refs/heads/main`을 확인한다. Environment를 지정하면 subject가 달라질 수 있다. 승인 완료 후에만 관리자가 ECR_PUBLISH_ENABLED를 정확히 `true`로 설정한다. 해제하거나 false로 두면 인증·조회·발행은 전부 생략한다.

## 재시도와 인계

- [발행 코드](ecr.py)는 승인된 부분집합만 한 실행의 불변 아티팩트로 전달받는다. 아티팩트 ID, 인덱스 digest, 실행 ID와 승인 범위, 체크아웃 SHA, 레이어를 재검증한 뒤 전용 Job에서 OIDC로 인증한다. 계정이 다르면 ECR에 접근하지 않는다. 장기 키와 배포 권한은 필요 없다.
- 태그는 main의 소문자 40자리 커밋 SHA만 허용한다. BatchGetImage의 명확한 ImageNotFound만 새로 올린다. 동일 매니페스트면 생략하고, 다른 digest 또는 조회 오류면 중단한다. Skopeo는 임시 로그인 파일과 --preserve-digests를 사용한다. 동시 발행과 복사 오류도 재조회 결과가 정확히 일치해야 성공한다.
- 일부 실패 시 요약에서 대상별 결과를 확인하고 보존 기간 1일 안에 같은 실행의 실패한 Job만 재시도한다. 설정 변경·만료 시 승인 범위와 산출물을 재검토한다. 기존 SHA 태그를 삭제하거나 덮어쓰지 않는다. 충돌 시 원인을 확인하고 필요한 수정은 새 커밋에서 검증한다.
- 인계 시 서비스별 전체 SHA, 저장소 URI, 검증된 digest와 이전 승인 digest를 함께 기록한다. 롤백은 운영 담당자가 이전 승인 URI@digest를 확인해 별도 절차로 수행한다. 이 작업은 GitOps PR이나 배포를 만들지 않는다. 권한 회수 시 스위치를 끄고 진행 중인 작업과 세션을 확인한 다음 대상 요청과 인프라 권한을 회수한다.
- 실제 OIDC 발급, STS 역할 획득, ECR 허용·거부와 동시 발행은 AWS 사용 승인 후 별도로 검증한다.
