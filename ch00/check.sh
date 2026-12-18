#!/usr/bin/env bash
# 0장 확인 스크립트. 키가 없으면 API 단계는 건너뛴다.
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"

if [ -f uv.lock ]; then uv sync --locked; else uv sync; fi

echo "== 단위 테스트(네트워크 없음, live는 키 있을 때만) =="
uv run pytest -q

echo "== 실패 장면: 가짜 키 유출 재현 =="
demo="$(uv run python scripts/leak_demo.py)"
echo "$demo"
grep -q "찾은 비밀값 후보: 0건" <<<"$demo"
grep -q "커밋 종료 코드 1" <<<"$demo"
grep -q "커밋 종료 코드 0" <<<"$demo"

echo "== 키가 없을 때 친절한 오류 =="
tmp="$(mktemp -d)"
if (cd "$tmp" && env -u GEMINI_API_KEY -u GOOGLE_API_KEY \
      uv run --project "$here" python -m ragkit.check) 2>"$tmp/err"; then
  echo "키 없이 성공하면 안 됨"; exit 1
fi
grep -q "키를 찾지 못했습니다" "$tmp/err"
rm -rf "$tmp"

if uv run python -c "from ragkit.config import has_api_key as h; \
exit(0 if h() else 1)"; then
  echo "== 실제 호출: 점검(같은 호출 두 번째는 캐시) =="
  out="$(uv run python -m ragkit.check)"
  echo "$out"
  grep -q "API 2회, 캐시 2회" <<<"$out"
else
  echo "(키 없음: ragkit.check 실제 호출 건너뜀)"
fi
echo "확인 끝"
