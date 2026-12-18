#!/usr/bin/env bash
# 3장 확인 스크립트: 0~2장 확인 + 3장 명령.
# 2·3장 명령은 캐시에서 키 없이 재생한다. 키가 없으면 API 단계는 건너뜀
# bge-m3(선택 절)는 CHECK_OPEN=1일 때만: torch CPU판 설치 + 모델 2.2GB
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

echo "== 2장 1: 문서 36개와 사실표 대조(키 불필요) =="
out="$(uv run python -m ragkit.labs.check_docs)"
echo "$out"
grep -q "\[대조\] 문제 0건" <<<"$out"

echo "== 2장 2: 청크 보기(키 불필요) =="
out="$(uv run python -m ragkit.labs.chunks)"
echo "$out"
grep -q "청크 71개" <<<"$out"

echo "== 2장 3·4(3장 검색으로 교체 뒤): v0·baseline 캐시 재생(키 없이) =="
out="$(env -u GEMINI_API_KEY -u GOOGLE_API_KEY \
  uv run python -m ragkit.labs.rag "내일 반차 써도 돼요?")"
echo "$out"
grep -q "API 0회" <<<"$out"
out="$(env -u GEMINI_API_KEY -u GOOGLE_API_KEY \
  uv run python -m ragkit.labs.baseline)"
echo "$out"
grep -q "데모형 3문항: 2 / 3" <<<"$out"
grep -q "실제형 7문항: 0 / 5" <<<"$out"
grep -q "답변 2" <<<"$out"
grep -q "API 0회" <<<"$out"
test -f index/ch02-v0.npy && test -f runs/ch02-baseline.jsonl
echo "== 2장 4: 사람이 고치기 전(리뷰 파일 빼고, 저장 안 함) =="
before="$(md5sum runs/ch02-baseline.jsonl)"
out="$(env -u GEMINI_API_KEY -u GOOGLE_API_KEY \
  uv run python -m ragkit.labs.baseline --no-review)"
echo "$out"
grep -q "실제형 7문항: 0 / 7" <<<"$out"
grep -q "q06   실제  지어냄?       맞음?" <<<"$out"
test "$before" = "$(md5sum runs/ch02-baseline.jsonl)"

nokey() { env -u GEMINI_API_KEY -u GOOGLE_API_KEY "$@"; }

echo "== 3장 1: 2차원 손 계산(키 불필요) =="
out="$(uv run python -m ragkit.labs.hand_calc)"
echo "$out"
grep -q "코사인이 큰 순 C > A > B" <<<"$out"

echo "== 3장 2: Gemini 벡터 길이(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.norms)"
echo "$out"
test "$(grep -c '길이 최소 1.000000, 최대 1.000000' <<<"$out")" = 2

echo "== 3장 3: 길이를 바꾼 벡터(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.scaled)"
echo "$out"
grep -q "정규화 뒤 내적   정답 문서 9 / 9   겹침 5.0 / 5" <<<"$out"

echo "== 3장 4: 접두어 실험(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.prefix)"
echo "$out"
grep -q "API 0회" <<<"$out"

echo "== 3장 5: 실패 사례 — 목록 그대로 넘기면 벡터 1개(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.batch_trap)"
echo "$out"
grep -q "글 3개 → 벡터 1개" <<<"$out"
grep -q "ValueError: 글 3개에 벡터 1개" <<<"$out"

echo "== 3장 6: 3,072 대 768차원(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.dims)"
echo "$out"
grep -q "API 0회" <<<"$out"

echo "== 3장 7: 전수 검색 속도(가짜 벡터, 키 불필요) =="
out="$(uv run python -m ragkit.labs.speed)"
echo "$out"
grep -q "100,000" <<<"$out"

if [ "${CHECK_OPEN:-0}" = 1 ]; then
  echo "== 3장 8(선택): bge-m3 =="
  uv sync --locked --group open
  out="$(nokey uv run python -m ragkit.labs.bge_m3)"
  echo "$out"
  grep -q "1024차원" <<<"$out"
else
  echo "(CHECK_OPEN=1이 아니라 bge-m3 선택 절은 건너뜀)"
fi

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
