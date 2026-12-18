"""0장 실패 장면: 노트북 셀에 넣은 API 키가 git 기록에 남는다.

임시 git 저장소에서 가짜 키로 재현한다. 진짜 키는 쓰지 않는다.
실행: uv run python scripts/leak_demo.py
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

# 가짜 키. 실제 구글 키 형식(AIza로 시작)은 일부러 흉내 내지 않음
FAKE_KEY = "FAKE_demo_key_9fK2xQ7LmB4tR8vZ1nW6pY3s"

# 내 git 설정(서명·훅 등)과 섞이지 않게 임시 저장소 전용 환경
GIT_ENV = os.environ | {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "demo",
    "GIT_AUTHOR_EMAIL": "demo@example.com",
    "GIT_COMMITTER_NAME": "demo",
    "GIT_COMMITTER_EMAIL": "demo@example.com",
}


def run(repo: Path, *cmd: str) -> int:
    """명령을 보여 주고 실행한 뒤, 출력을 그대로 찍는다."""
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(
        cmd, cwd=repo, env=GIT_ENV, capture_output=True, text=True
    )
    for line in (result.stdout + result.stderr).strip().splitlines():
        print(f"  {line}")
    return result.returncode


def write_notebook(path: Path, lines: list[str]) -> None:
    """코드 셀 하나짜리 .ipynb를 쓴다."""
    cell = {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": lines}
    notebook = {"cells": [cell], "metadata": {},
                "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")


def scan(repo: Path) -> None:
    """detect-secrets로 지금 파일만 검사하고 건수를 찍는다."""
    print("$ detect-secrets scan")
    result = subprocess.run(
        ["detect-secrets", "scan"], cwd=repo, env=GIT_ENV,
        capture_output=True, text=True, check=True,
    )
    found = json.loads(result.stdout)["results"]
    total = sum(len(items) for items in found.values())
    print(f"  찾은 비밀값 후보: {total}건")
    for name, items in found.items():
        for item in items:
            print(f"  {name}:{item['line_number']} {item['type']}")


def install_hook(repo: Path) -> None:
    """커밋 직전에 올라가는 파일을 검사하는 pre-commit 훅."""
    hook_exe = Path(shutil.which("detect-secrets-hook")).as_posix()
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        f'exec "{hook_exe}" $(git diff --cached --name-only)\n'
    )
    hook.chmod(0o755)
    print("(pre-commit 훅 설치: 커밋할 파일을 detect-secrets로 검사)")


KEY_CELL = [
    "import os\n",
    f'os.environ["GEMINI_API_KEY"] = "{FAKE_KEY}"\n',
    "from google import genai\n",
    "client = genai.Client()\n",
]
SAFE_CELL = [
    "from google import genai\n",
    "client = genai.Client()  # 키는 환경 변수(.env)에서\n",
]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="leak-demo-") as tmp:
        repo = Path(tmp)
        notebook = repo / "try.ipynb"
        run(repo, "git", "init", "-q", "-b", "main")

        print("\n== 1. 노트북 셀에 키를 넣고 커밋 ==")
        write_notebook(notebook, KEY_CELL)
        run(repo, "git", "add", "try.ipynb")
        run(repo, "git", "commit", "-q", "-m", "실험 노트북")

        print("\n== 2. 실수를 알고 셀에서 키를 지운 뒤 다시 커밋 ==")
        write_notebook(notebook, SAFE_CELL)
        run(repo, "git", "commit", "-q", "-am", "키 지움")

        print("\n== 3. 지금 파일만 검사하면 깨끗하다 ==")
        scan(repo)

        print("\n== 4. 그러나 git 기록에는 키가 남아 있다 ==")
        run(repo, "git", "log", "--oneline", "-S", FAKE_KEY)
        run(repo, "git", "grep", "-n", FAKE_KEY, "HEAD~1")

        print("\n== 5. 커밋 전에 막기: 같은 실수를 다시 하면 ==")
        install_hook(repo)
        write_notebook(notebook, KEY_CELL)
        run(repo, "git", "add", "try.ipynb")
        code = run(repo, "git", "commit", "-q", "-m", "다시 실험")
        print(f"  -> 커밋 종료 코드 {code} (0이 아니면 막힘)")

        print("\n== 6. 바른 방법: 키는 .env에, .env는 .gitignore에 ==")
        write_notebook(notebook, SAFE_CELL)
        (repo / ".env").write_text(f"GEMINI_API_KEY={FAKE_KEY}\n")
        (repo / ".gitignore").write_text(".env\n")
        run(repo, "git", "add", "-A")
        run(repo, "git", "status", "--short")
        run(repo, "git", "check-ignore", "-v", ".env")
        code = run(repo, "git", "commit", "-q", "-m", "키는 .env로")
        print(f"  -> 커밋 종료 코드 {code}")

    print("\n기록에 한 번 들어간 키는 지워도 남는다.")
    print("실제로 그랬다면 그 키를 폐기하고 새로 발급한다.")


if __name__ == "__main__":
    main()
