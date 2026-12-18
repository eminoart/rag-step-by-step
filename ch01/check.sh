#!/usr/bin/env bash
# 1장 확인 스크립트: 0장 확인 + 1장 명령. 키가 없으면 API 단계는 건너뜀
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

echo "== 1장: 프로젝트 밖에서 --doc을 주면 친절한 안내(키 불필요) =="
if (cd "$tmp" && uv run --project "$here" python -m ragkit.labs.ask \
      "연차는?" --doc data/policy/leave.md) 2>"$tmp/err"; then
  echo "없는 문서로 성공하면 안 됨"; exit 1
fi
cat "$tmp/err"
grep -q "문서 파일을 찾지 못했습니다" "$tmp/err"
if grep -q "Traceback" "$tmp/err"; then
  echo "트레이스백 대신 안내만 나와야 함"; exit 1
fi
rm -rf "$tmp"

if uv run python -c "from ragkit.config import has_api_key as h; \
exit(0 if h() else 1)"; then
  echo "== 실제 호출: 점검(같은 호출 두 번째는 캐시) =="
  out="$(uv run python -m ragkit.check)"
  echo "$out"
  grep -q "API 2회, 캐시 2회" <<<"$out"

  q="연차를 반반차로 나눠 쓸 수 있나요? 신청은 언제까지 하나요?"
  echo "== 1장 1: 질문 하나(문서 없이) =="
  uv run python -m ragkit.labs.ask "$q"

  echo "== 1장 2: 같은 질문 다섯 번, 다시 돌리면 전부 캐시 =="
  out="$(uv run python -m ragkit.labs.ask "$q" --times 5)"
  echo "$out"
  grep -q "같은 질문 5번" <<<"$out"
  out="$(uv run python -m ragkit.labs.ask "$q" --times 5)"
  echo "$out"
  grep -q "API 0회, 캐시 5회" <<<"$out"

  echo "== 1장 3: 한국어·영어 토큰 수 =="
  uv run python -m ragkit.labs.tokens

  echo "== 1장 4: 문서를 넣고 묻기 =="
  uv run python -m ragkit.labs.ask "$q" --doc data/policy/leave.md

  echo "== 1장 5: 문장 세 개 코사인 유사도 =="
  out="$(uv run python -m ragkit.labs.similarity)"
  echo "$out"
  grep -q "길이 3072" <<<"$out"
else
  echo "(키 없음: ragkit.check와 1장 실습 명령 1~5 실제 호출 건너뜀)"
fi
echo "확인 끝"
