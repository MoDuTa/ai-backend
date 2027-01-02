"""Render the platform specification as a portable HTML file."""

import argparse
import mimetypes
import re
import subprocess
from base64 import b64encode
from html import escape, unescape
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import markdown2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/platform/feature-spec.md"
DEFAULT_OUTPUT = ROOT / "output/docs/feature-spec.html"
GITHUB_BLOB = "https://github.com/MoDuTa/ai-backend/blob/"

STYLE = """
:root {
  color-scheme: light;
  font-family: "Noto Sans KR", "Malgun Gothic", system-ui, sans-serif;
  line-height: 1.65;
  word-break: keep-all;
  background: #f0f5f3;
  color: #15332d;
}
body { margin: 0; }
header { background: #103e36; color: white; padding: .8rem 1.5rem; }
header a { color: inherit; text-decoration: none; font-weight: 700; }
main {
  box-sizing: border-box;
  background: white;
  margin: 2rem auto;
  max-width: 68rem;
  padding: clamp(1rem, 4vw, 3rem);
  border: 1px solid #d9e6e1;
  border-radius: .75rem;
}
h1, h2, h3 { line-height: 1.35; overflow-wrap: anywhere; }
h1 { font-size: clamp(1.65rem, 4vw, 2.5rem); margin-top: 0; }
h2 {
  margin-top: 3rem;
  padding-bottom: .45em;
  border-bottom: 2px solid #8abfb0;
}
h3 { margin-top: 2rem; }
a { color: #006756; text-underline-offset: .18em; }
a[id] { scroll-margin-top: 1rem; }
p, li, td, th { overflow-wrap: anywhere; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 1rem 0;
}
th, td {
  padding: .6rem .85rem;
  border-bottom: 1px solid #d4e4de;
  text-align: left;
  vertical-align: top;
}
th { color: white; background: #185346; }
tbody tr:nth-child(even) { background: #f3f8f5; }
img {
  border: 1px solid #d4e4de;
  border-radius: .5rem;
  max-width: 100%;
  height: auto;
}
pre { overflow: auto; padding: .85rem; background: #ecf5f1; border-radius: .4rem; }
:not(pre) > code { background: #ecf5f1; padding: .12em .25em; }
@media (max-width: 40rem) {
  main { margin: 0; border-radius: 0; }
  th, td { padding: .4rem; }
}
"""


def read_git_reference(ref: str) -> tuple[str, set[str]]:
    """Resolve a Git reference once and collect the paths it can link to."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            encoding="utf-8",
        ).strip()
        paths = subprocess.check_output(
            ["git", "ls-tree", "-r", "-z", "--name-only", commit],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            encoding="utf-8",
        )
    except FileNotFoundError as error:
        raise ValueError("--ref 사용에는 Git이 필요합니다.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"--ref의 Git 판본을 읽을 수 없습니다: {ref}") from error
    return commit, set(paths.rstrip("\0").split("\0"))


def resolve_reference(
    match: re.Match[str], link_base: str, reference_paths: set[str] | None
) -> str:
    """Embed repository images and point related source files to GitHub."""
    attribute, value = match.groups()
    url = urlsplit(unescape(value))
    if url.scheme or url.netloc or not url.path:
        return match.group(0)
    target = (SOURCE.parent / unquote(url.path)).resolve()
    relative = target.relative_to(ROOT)
    if not target.is_file():
        raise FileNotFoundError(relative)
    if attribute == "src":
        relative.relative_to("docs/images")
        content_type, _ = mimetypes.guess_type(target)
        if content_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            raise ValueError(f"지원하지 않는 이미지 형식: {relative}")
        encoded = b64encode(target.read_bytes()).decode("ascii")
        return f'src="data:{content_type};base64,{encoded}"'
    path = relative.as_posix()
    if reference_paths is not None and path not in reference_paths:
        raise ValueError(f"지정한 Git 판본에 링크 대상이 없습니다: {path}")
    suffix = urlunsplit(("", "", quote(path), url.query, url.fragment))
    return f'href="{escape(link_base + suffix, quote=True)}"'


def render(ref: str | None = None) -> str:
    commit, reference_paths = (
        ("develop", None) if ref is None else read_git_reference(ref)
    )
    link_base = f"{GITHUB_BLOB}{commit}/"
    fragment = markdown2.markdown(
        SOURCE.read_text(encoding="utf-8"), extras=["tables", "fenced-code-blocks"]
    )
    content = re.sub(
        r'\b(href|src)="([^"]+)"',
        lambda match: resolve_reference(match, link_base, reference_paths),
        fragment,
    )
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>모두타 학습 관리 플랫폼 기능 명세서</title>
<style>{STYLE}</style>
</head>
<body>
<header><a href="#top">모두타 학습 관리 플랫폼</a></header>
<main id="top">
{content}
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--ref", help="Pin repository links to the commit resolved from this Git ref."
    )
    args = parser.parse_args()
    try:
        html = render(args.ref)
    except ValueError as error:
        parser.error(str(error))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
