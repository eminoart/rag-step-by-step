"""3부 데이터 받기(12장): 쿠버네티스 한국어 문서 두 버전.

uv run python scripts/fetch_k8s_docs.py            # 없으면 받는다
uv run python scripts/fetch_k8s_docs.py --check    # 받지 않고 대조만

kubernetes/website 저장소의 release-1.35·release-1.36 브랜치에서
content/ko/docs 아래 .md 파일만 data/k8s-ko/<버전>/으로 복사한다.
브랜치는 움직일 수 있어 커밋을 고정해 받고, 받은 커밋과 파일 해시가
책(data/k8s-ko/README.md)과 같은지 대조한다. 다르면 종료 코드 1.
받는 동안은 임시 폴더에 담고 대조가 끝나야 <버전>/ 이름으로 옮겨서,
중간에 실패해도 반쯤 받은 폴더가 남지 않는다.
저장소에는 이미 받아 둔 사본이 있어 독자는 돌리지 않아도 된다.
문서 라이선스: CC BY 4.0, 저작자 The Kubernetes Authors.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/kubernetes/website.git"
SUBDIR = "content/ko/docs"
OUT = Path("data/k8s-ko")
# 버전 → (브랜치, 커밋, 파일 해시). 2026-12-15에 받은 브랜치 끝
RELEASES = {
    "v1.35": ("release-1.35", "8817d358864b70a9710c5ad34f78df6a239be33d",
              "e4ec167dcbcb"),
    "v1.36": ("release-1.36", "1de955ebabe7e17da1ebb4f582635491227f4157",
              "84ecc9f53737"),
}


def git(*args: str, cwd: Path) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True,
                          stdout=subprocess.PIPE, text=True)
    return done.stdout.strip()


def fetch(commit: str, work: Path) -> Path:
    """그 커밋의 content/ko/docs와 LICENSE만 받는다(blob은 필요한 것만)."""
    git("init", "-q", cwd=work)
    git("remote", "add", "origin", REPO, cwd=work)
    git("sparse-checkout", "set", "--no-cone", f"/{SUBDIR}/",
        "/LICENSE", cwd=work)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin",
        commit, cwd=work)
    git("checkout", "-q", "FETCH_HEAD", cwd=work)
    got = git("rev-parse", "HEAD", cwd=work)
    if got != commit:
        sys.exit(f"받은 커밋 {got}가 책의 커밋 {commit}과 다릅니다.")
    return work


def copy_markdown(src: Path, dst: Path) -> int:
    count = 0
    for path in sorted((src / SUBDIR).rglob("*.md")):
        target = dst / path.relative_to(src / SUBDIR)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        count += 1
    return count


def tree_hash(folder: Path) -> str:
    """파일 경로와 내용으로 만든 해시(받은 글이 책과 같은지 대조)."""
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*.md")):
        h.update(path.relative_to(folder).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def check_hash(folder: Path, version: str, expected: str) -> None:
    got = tree_hash(folder)
    if got != expected:
        sys.exit(f"[{version}] 해시 {got}가 책의 해시 {expected}와 "
                 "다릅니다. 파일이 바뀌었거나 덜 받았습니다.")


def download(version: str, commit: str, expected: str) -> int:
    """임시 폴더에 받아 대조한 뒤 OUT/<버전>으로 옮긴다."""
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = fetch(commit, Path(tmp))
        stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=OUT))
        try:
            n = copy_markdown(work, stage)
            check_hash(stage, version, expected)
            shutil.copyfile(work / "LICENSE", stage / "LICENSE")
        except BaseException:
            shutil.rmtree(stage)
            raise
    (stage / "LICENSE").replace(OUT / "LICENSE")
    stage.chmod(0o755)  # mkdtemp는 700으로 만든다
    stage.rename(OUT / version)  # 같은 폴더 안이라 한 번에 옮겨진다
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="쿠버네티스 한국어 문서")
    parser.add_argument("--check", action="store_true",
                        help="받지 않고 파일 수·해시만 대조한다")
    args = parser.parse_args()
    for version, (branch, commit, expected) in RELEASES.items():
        dst = OUT / version
        if not args.check and not dst.exists():
            n = download(version, commit, expected)
            print(f"[받음] {version}: {branch} {commit[:12]}, .md {n}개")
        if not dst.exists():
            sys.exit(f"{dst}가 없습니다. --check 없이 돌려 받으세요.")
        n = len(list(dst.rglob("*.md")))
        print(f"[{version}] 파일 {n}개, 해시 {tree_hash(dst)}")
        check_hash(dst, version, expected)


if __name__ == "__main__":
    main()
