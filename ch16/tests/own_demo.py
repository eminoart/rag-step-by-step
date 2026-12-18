"""16장 끝 흐름을 키 없이 한 번 보여 준다(검증관·작성자용 데모).

uv run python tests/own_demo.py

임시 프로젝트 폴더에 예시 문서 5개(tests/fixtures/own-docs)를 my-docs로
두고, 가짜 합성·가짜 임베딩(own_fakes)으로 4장 초안 → 검토 → 동결 →
기준선 대 하이브리드 → 보고서까지 돈다. API를 부르지 않는다(0원).
점수는 가짜 임베딩(글자 2-gram)의 값이라 뜻이 없다. 명령과 찍히는
줄의 모양, 생기는 파일만 본다.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

from own_fakes import DOCS, BigramEmbed, QuoteSynth, fill_review

import ragkit.config
import ragkit.labs.common
from ragkit.labs import freeze_own, make_evalset, own_report

COMMANDS = [
    (make_evalset, "--docs my-docs --n 20 --dry-run"),
    (make_evalset, "--docs my-docs --n 20 --yes"),
    (None, "검토 시트에 판정 적기(데모: 첫 줄 버림, 나머지 유지)"),
    (freeze_own, "--name my-docs --reviewer 나"),
    (own_report, "--name my-docs --change hybrid --dry-run"),
    (own_report, "--name my-docs --change hybrid --yes"),
]


def run(module, args: str) -> None:
    print(f"$ uv run python -m {module.__name__} {args}")
    sys.argv = [module.__name__, *args.split()]
    try:
        module.main()
    except SystemExit as e:  # 안내하고 멈춘 경우도 그대로 보여 준다
        print(e)
    print()


def main() -> None:
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        os.environ.pop(key, None)
    ragkit.config.find_dotenv = lambda **_: ""  # .env도 읽지 않는다
    synth, embed = QuoteSynth(), BigramEmbed()
    make_evalset.synth_gemini = lambda: synth
    ragkit.labs.common.GeminiLLM = lambda: embed
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        shutil.copytree(DOCS, "my-docs")
        for module, args in COMMANDS:
            if module is None:
                print(f"# {args}\n")
                fill_review(Path("evalsets/own/review/my-docs-review.csv"))
                continue
            run(module, args)
        print("$ cat reports/own-my-docs.md")
        print(Path("reports/own-my-docs.md").read_text("utf-8"))
        made = sorted(str(p) for p in Path().rglob("*")
                      if p.is_file() and not str(p).startswith("my-docs"))
        print("[생긴 파일]\n" + "\n".join(f"  {p}" for p in made))


if __name__ == "__main__":
    main()
