"""정책 저장과 검증 기록에서 공통으로 사용하는 계산 코드 판본."""

from hashlib import sha256
from pathlib import Path


def code_hash() -> str:
    base = Path(__file__).parent
    digest = sha256()
    for path in sorted(base.rglob("*.py")):
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()
