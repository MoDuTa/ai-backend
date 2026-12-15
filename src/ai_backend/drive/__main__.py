"""Google Drive 권한 승인과 연결 검사."""

import argparse
import os

from .auth import Client, DriveError
from .client import Drive, root_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("login", "check"))
    parser.add_argument("--jobs", action="store_true", help="작업 기록 전용 인증 사용")
    parser.add_argument(
        "--region", choices=("seoul", "daejeon"), help="지역 카탈로그도 검사"
    )
    args = parser.parse_args()
    try:
        root_id()  # 브라우저를 열기 전에 필수 설정을 검사한다.
        client = Client.load(jobs=args.jobs)
        token = None
        if args.action == "login":
            if os.getenv(client.token_env):
                raise DriveError(
                    f"login은 {client.token_env}을 해제한 로컬 PC에서 실행하세요."
                )
            token = client.login()
        with client.session(token) as session:
            drive = Drive(session)
            if args.jobs:
                drive.check_job_access()
            folders = drive.folders()
            if token:
                # 새 계정으로 공유 루트 조회까지 성공해야 이전 인증을 교체한다.
                client.save_token(token)
            print(f"bike-ai 연결 성공 · 하위 폴더 {len(folders)}개")
            print(" / ".join(folders))
            if args.region:
                catalog = drive.catalog(args.region)
                print(
                    f"{args.region} 카탈로그 검증 완료 · 피처 묶음 {len(catalog.groups)}개"
                )
    except DriveError as exc:
        parser.exit(1, f"오류: {exc}\n")
    except OSError:
        parser.exit(1, "오류: 로컬 인증 저장 위치와 접근 권한을 확인하세요.\n")


if __name__ == "__main__":
    main()
