#!/usr/bin/env bash
# 16장 확인 스크립트: 단위 테스트 + 16장 명령.
# 0~15장 명령 확인은 ch15/check.sh에 있다(그 장들의 큰 임베딩 캐시
# ch10~15-embed.jsonl.gz는 이 폴더에 복사하지 않았다).
# 16장 명령은 모두 캐시에서 키 없이 재생한다(0원, API 0회).
# 16장: 결과 전 규칙(ch16_rules), 세 칸 + 숨은 기본값 사다리 재생
# (ch16-embed·ch16-answers·ch16-judge, 직접 칸은 ch07 캐시), 코드 줄 수,
# 지연 기록 읽기(ch16-latency), 최종 보고서 다시 만들기(reports/)
# 지연을 다시 재는 것(labs.ch16_latency --fresh)은 CHECK_LATENCY=1이고
# 키가 있을 때만(약 6분·약 $0.1)
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"

nokey() {
  env -u GEMINI_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY "$@"
}

uv sync --locked --group framework

echo "== 단위 테스트(키 없이, 10~15장 재생 테스트는 그 장 폴더에서) =="
nokey uv run --group framework pytest -q

echo "== 16장 1: 판정 규칙 파일이 결과 전 커밋(7d08d1e0) 그대로 =="
sha256sum src/ragkit/labs/ch16_rules.py | grep -q "^b27809dc"

echo "== 16장 2: 세 칸·숨은 기본값 사다리 재생(키 없이) =="
out="$(nokey uv run --group framework python -m ragkit.labs.ch16_port)"
echo "$out"
grep -qF "| Hit@1 | 0.67 [0.55, 0.78] |" <<<"$out"
grep -qF "원인 좇은 단계 수: 6" <<<"$out"
grep -qF "→ 판정: 맞춤으로 재현 성공" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 16장 3: 코드 줄 수(직접 vs LangChain 판) =="
out="$(uv run --group framework python -m ragkit.labs.ch16_lines)"
echo "$out"
grep -qF "| 직접(2부 최종) | 329 | - | 329 |" <<<"$out"
grep -qF "| LangChain 판 | 98 | 116 | 214 |" <<<"$out"

echo "== 16장 4: 지연 기록(캐시 없이 잰 값, 보고만) =="
out="$(nokey uv run --group framework python -m ragkit.labs.ch16_latency)"
echo "$out"
grep -qF "| 직접(2부 최종) | 76 | 0 |" <<<"$out"
grep -qF "| LangChain 맞춤 | 76 | 0 |" <<<"$out"
if [ "${CHECK_LATENCY:-0}" = 1 ] && [ -n "${GEMINI_API_KEY:-}" ]; then
  tmp="$(mktemp -d)"
  tar cf - --exclude=_output --exclude=__pycache__ . | (cd "$tmp" && tar xf -)
  rm -f "$tmp/cache/ch16-latency.jsonl"
  (cd "$tmp" && uv run --project "$here" --group framework \
      python -m ragkit.labs.ch16_latency --fresh) | tail -6
fi

echo "== 16장 5: 최종 보고서를 다시 만들어도 같다 =="
before="$(md5sum reports/final.md)"
nokey uv run --group framework python -m ragkit.labs.ch16_report
[ "$(md5sum reports/final.md)" = "$before" ]
grep -qF "부끼리 점수를 견주지 않는다" reports/final.md

echo "== 16장 6: 캐시가 없고 키도 없으면 친절한 오류 =="
tmp="$(mktemp -d)"
tar cf - --exclude=_output --exclude=__pycache__ . | (cd "$tmp" && tar xf -)
rm -f "$tmp/cache/ch16-answers.jsonl" "$tmp/cache/ch16-latency.jsonl"
if (cd "$tmp" && nokey uv run --project "$here" --group framework \
      python -m ragkit.labs.ch16_port) 2>"$tmp/err" >/dev/null; then
  echo "캐시·키 없이 성공하면 안 됨"; exit 1
fi
grep -q "키를 찾지 못했습니다" "$tmp/err"
if (cd "$tmp" && nokey uv run --project "$here" --group framework \
      python -m ragkit.labs.ch16_latency) 2>"$tmp/err" >/dev/null; then
  echo "지연 기록 없이 성공하면 안 됨"; exit 1
fi
grep -q "지연 기록이 없습니다" "$tmp/err"
rm -rf "$tmp"

echo "== 16장 7: 결과 파일에 키 꼴 문자열이 없다 =="
pattern='AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}'
if grep -rqE "$pattern" cache/ch16-*.jsonl _output src tests reports; then
  echo "16장 파일에 키 꼴 문자열"; exit 1
fi
# 임베딩 캐시는 벡터(base64 글, output 칸)를 빼고 본다
if zcat cache/ch16-embed.jsonl.gz | python3 -c "
import json, sys
for line in sys.stdin:
    row = json.loads(line)
    row.pop('output')
    print(json.dumps(row, ensure_ascii=False))" \
    | grep -qE "$pattern"; then
  echo "16장 임베딩 캐시에 키 꼴 문자열"; exit 1
fi
# 지연 기록에는 질문 원문이 없다(해시만)
! grep -q '"question"' cache/ch16-latency.jsonl

echo "== 16장 8: 내 문서로 보고서 한 줄까지(가짜 모델, 키 없이, 0원) =="
out="$(nokey uv run --group framework python tests/own_demo.py)"
echo "$out" | tail -25
grep -qF "[동결] 18문항" <<<"$out"
grep -qF "[규칙] 결과를 보기 전에 정한 규칙" <<<"$out"
grep -qF "[판정] 하이브리드 RRF(8장): " <<<"$out"
grep -qF "**결정** " <<<"$out"
grep -qF "reports/own-my-docs.md" <<<"$out"
# 보고서·초안은 커밋하지 않는다
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  for f in reports/own-x.md evalsets/own/x.jsonl cache/own/x runs/x/y; do
    git check-ignore -q "$f"
  done
fi

echo "16장 확인 끝"
