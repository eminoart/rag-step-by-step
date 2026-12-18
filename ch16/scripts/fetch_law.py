"""4부 데이터 받기(14장): 근로기준법·시행령·시행규칙 세 파일.

uv run python scripts/fetch_law.py            # 없는 파일만 받는다
uv run python scripts/fetch_law.py --check    # 받지 않고 대조만

원천은 법제처 국가법령정보센터다. 공식 Open API는 인증키와 호출
장비 IP 등록이 필요해, 그 API 응답을 Markdown으로 옮겨 둔 공개 사본
legalize-kr의 커밋 하나를 고정해 raw 주소로 받는다. 받은 바이트의
sha256이 책(data/law-kr/README.md)과 다르면 저장하지 않고 종료 코드 1.
같은 폴더의 '법률.md'는 1997년에 폐지된 옛 근로기준법이라 쓰지 않는다
(현행 법률은 '법률(법률).md', 법령MST 290781).
저장소에는 이미 받아 둔 사본이 있어 독자는 돌리지 않아도 된다.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from urllib.parse import quote

COMMIT = "7b2f7c004205e360047969b047bf8aabeab39daf"
BASE = ("https://raw.githubusercontent.com/legalize-kr/legalize-kr/"
        f"{COMMIT}/kr/")
FOLDER = "근로기준법/"
OUT = Path("data/law-kr")
# 저장할 이름 → (사본 속 파일 이름, sha256)
FILES = {
    "act.md": (  # 근로기준법
        "법률(법률).md",
        "c98d24ccf539f78993a82b90432ab5d2015aad500371d34de01f98d12b9838f2"),
    "decree.md": (  # 시행령
        "시행령.md",
        "08362741b3cabfa7cee11404a01de790381a83005b8960b2fd56a67f919491ed"),
    "rule.md": (  # 시행규칙
        "시행규칙.md",
        "b6e4c22d59dd4ef45dce9ba492127c154408258382ce8c4bcaea5aa139c6ece2"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(source: str) -> bytes:
    url = BASE + quote(FOLDER + source)  # 한글·괄호는 퍼센트 인코딩
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def check(name: str, data: bytes, expected: str) -> None:
    got = sha256(data)
    if got != expected:
        sys.exit(f"[{name}] sha256 {got[:12]}…가 책의 값 {expected[:12]}…"
                 "와 다릅니다. 파일이 바뀌었거나 덜 받았습니다.")


def main() -> None:
    parser = argparse.ArgumentParser(description="근로기준법 세 파일")
    parser.add_argument("--check", action="store_true",
                        help="받지 않고 sha256만 대조한다")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (source, expected) in FILES.items():
        path = OUT / name
        if not args.check and not path.exists():
            data = download(source)
            check(name, data, expected)  # 맞을 때만 저장
            path.write_bytes(data)
            print(f"[받음] {source} → {path}")
        if not path.exists():
            sys.exit(f"{path}가 없습니다. --check 없이 돌려 받으세요.")
        data = path.read_bytes()
        check(name, data, expected)
        print(f"[대조] {path}: {len(data):,}바이트, sha256 "
              f"{sha256(data)[:12]}… 일치")


if __name__ == "__main__":
    main()
