#!/usr/bin/env bash
# 15장 확인 스크립트: 0~14장 확인 + 15장 명령.
# 15장: 다섯 칸 재생(ch15-long-*·ch15-agent·ch15-latency, 14장 칸은
# 14장 캐시), 판정(ch15-judge), 위치 실험(ch15-position), 실행 기록,
# Adaptive 라우터(ch15-router, 보고용·판정 밖)
# 2~15장 명령은 캐시에서 키 없이 재생한다. 키가 없으면 API 단계는 건너뜀
# 14장 1단계: 법령 원문 sha256 대조, 조문 청크·토큰(cache/ch14-tokens.json),
# 평가 세트 초안 law-v1-draft 재생(cache/ch14-synth·ch14-embed)
# 14장 2단계: 규칙·개념 그래프(ch14-concepts), 칸 재생(ch14-answers·
# ch14-latency 기록), 판정(ch14-judge), 실패 장면, f125(7·8장 캐시),
# 온톨로지 제약 검사(ch14-concepts·관계 정확도 시트 읽기만)
# 13장 지연·비용은 cache/ch13-latency-*.jsonl 기록(트레이스)을 읽는다.
# 이 CPU·키로 다시 재는 것(labs.latency --fresh)은 CHECK_LATENCY=1일 때만
# (Gemini 약 6분·약 $0.3, 키 필요. OpenAI·Ollama는 README 참고)
# 12장 규모별 지연은 cache/ch12-scale.json 기록을 읽는다. 이 CPU로 다시
# 재는 것(labs.scale --fresh, 4코어 약 7분, 메모리 16GB 이상)은
# CHECK_SCALE=1일 때만
# 11장 오픈 모델 벡터·미세조정 점수는 cache/ch11-*에서 재생(모델 불필요)
# 미세조정을 이 CPU로 다시 학습하는 것은 CHECK_FINETUNE=1일 때만(약 45분)
# 9장 리랭커 점수·시간은 cache/ch09-rerank.jsonl에서 재생(모델 불필요)
# 10장 문맥·질문 바꾸기·지연은 cache/ch10-*에서 재생(키 불필요)
# Ragas 상자(6장 선택)는 CHECK_RAGAS=1일 때만 설치(uv sync --group ragas)
# GPT 실제 호출(6장 두 번째 채점자)은 CHECK_GPT=1이고 OPENAI_API_KEY가
# 있을 때만(uv sync --group gpt). 일치도는 cache/ch06-gpt.jsonl로 재생
# 7장 세 번째 모델(gpt-6.2-astra) 라벨은 cache/ch07-astra.jsonl로 재생
# bge-m3(선택 절)는 CHECK_OPEN=1일 때만: torch CPU판 설치 + 모델 2.2GB
# (9장 리랭커 A를 실제로 한 번 돌리는 것도 CHECK_OPEN=1, 모델 약 0.5GB)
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

nokey() {
  env -u GEMINI_API_KEY -u GOOGLE_API_KEY -u OPENAI_API_KEY "$@"
}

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

echo "== 4장 1: 평가 세트 초안 다시 만들기(캐시 재생, 같은 파일) =="
before="$(md5sum evalsets/policy-v1-draft.jsonl)"
sheet=evalsets/review/policy-v1-review
sheet_before="$(md5sum $sheet.csv)"
out="$(nokey uv run python -m ragkit.labs.make_evalset)"
echo "$out"
grep -q "\[② 합성\] gemini-3.8-flash 120회" <<<"$out"
grep -q "2장 10 + 새 50 = 60문항" <<<"$out"
grep -q "API 0회" <<<"$out"
test "$before" = "$(md5sum evalsets/policy-v1-draft.jsonl)"
# 작가 판정이 든 시트는 그대로 두고 빈 시트는 -new로(확인 뒤 지움)
grep -q "이미 검토한 시트가 있어(판정 60개)" <<<"$out"
test "$sheet_before" = "$(md5sum $sheet.csv)"
rm "$sheet-new.csv" "$sheet-new.md"

pin="--evalset policy-v1-draft"  # 작가 검토 전 초안의 숫자로 확인
echo "== 4장 2: 지표 손 계산(q06·q08) =="
out="$(nokey uv run python -m ragkit.labs.metric_calc $pin)"
echo "$out"
test "$(grep -c '(손 계산과 같음)' <<<"$out")" = 2

echo "== 4장 3: v0 점수표 =="
out="$(nokey uv run python -m ragkit.labs.evaluate $pin)"
echo "$out"
grep -q "| Recall@5 | 0.96 \[0.90, 1.00\] |" <<<"$out"
grep -q "| Hit@1 | 0.88 \[0.78, 0.96\] |" <<<"$out"
grep -q "API 0회" <<<"$out"

echo "== 4장 4: 부트스트랩 =="
out="$(nokey uv run python -m ragkit.labs.bootstrap_demo $pin)"
echo "$out"
grep -q "\[③ 전체 50문항\] 0.88 \[0.78, 0.96\]" <<<"$out"

echo "== 4장 5: 3장 실험을 평가 세트로 + 점수표 비교 =="
out="$(nokey uv run python -m ragkit.labs.variants $pin)"
echo "$out"
grep -q "API 0회" <<<"$out"
runs=runs/policy-v1-draft
out="$(uv run python -m ragkit.eval.report "$(ls $runs/*-q-doc-prefix.json)" \
  --base "$(ls $runs/*-v0.json)")"
echo "$out"
grep -q "| MRR@10 | 0.92 | 0.88 |" <<<"$out"
grep -q "| Hit@1 | 0.88 | 0.80 | -0.080 \[-0.160, -0.020\] |" <<<"$out"

echo "== 4장 6: 실패 사례 — 청크 id판 평가 세트 =="
out="$(nokey uv run python -m ragkit.labs.chunk_ids $pin)"
echo "$out"
grep -q "| 300자 | 125 | 0.94" <<<"$out"
grep -q "API 0회" <<<"$out"

echo "== 4장 7: 검색은 맞았는데 답이 틀린 문항 =="
out="$(nokey uv run python -m ragkit.labs.answer_check $pin)"
echo "$out"
grep -q "답이 틀린 문항 2개" <<<"$out"
grep -q "API 0회" <<<"$out"

echo "== 4장 8: 장 끝 과제, 내 문서 폴더로 미리 보기(부르지 않음) =="
before="$(ls cache evalsets evalsets/review | md5sum)"
out="$(nokey uv run python -m ragkit.labs.make_evalset \
  --docs data/policy --name trial --dry-run)"
echo "$out"
grep -q "\[예상\] 합성 gemini-3.8-flash 20회(캐시 0회)" <<<"$out"
grep -q "API 0회" <<<"$out"
test "$before" = "$(ls cache evalsets evalsets/review | md5sum)"
if nokey uv run python -m ragkit.labs.make_evalset --docs data/policy \
    --name trial </dev/null >/dev/null; then
  echo "--yes 없이 진행하면 안 됨"; exit 1
fi

echo "== 4장 9: 작가 검토로 동결한 평가 세트(policy-v1이 기본) =="
out="$(nokey uv run python -m ragkit.labs.evaluate)"
echo "$out"
grep -q "\[평가 세트\] policy-v1:" <<<"$out"
grep -q "| MRR@10 | 0.90 \[0.83, 0.96\] |" <<<"$out"
grep -q "| Hit@1 | 0.86 \[0.76, 0.94\] |" <<<"$out"
grep -q "API 0회" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.evaluate --show c059 \
  --vs policy-v1-draft)"
echo "$out"
grep -q "| 1 | faq-04 0–500 | 0.780 | ① | - |" <<<"$out"
grep -q "| MRR@10 | 1.00 | 0.33 |" <<<"$out"
grep -q "| Hit@1 | 1.00 | 0.00 |" <<<"$out"
grep -q "API 0회" <<<"$out"
err="$(mktemp)"
if nokey uv run python -m ragkit.labs.freeze_evalset \
    --reviewer 작가 2>"$err"; then
  echo "동결본을 덮어쓰면 안 됨"; exit 1
fi
cat "$err"
grep -q "이미 동결했습니다" "$err"
rm "$err"

echo "== 4장 10: 문서 한 글자를 바꾸면 평가를 멈춤(사본에서) =="
tmp="$(mktemp -d)"
cp -r data evalsets "$tmp"
sed -i 's/3영업일 전까지 인사/5영업일 전까지 인사/' "$tmp/data/policy/leave.md"
if (cd "$tmp" && nokey uv run --project "$here" python -m \
      ragkit.labs.evaluate) 2>"$tmp/err"; then
  echo "바뀐 문서로 평가하면 안 됨"; exit 1
fi
cat "$tmp/err"
grep -q "만들 때와 다릅니다" "$tmp/err"
grep -q "q01" "$tmp/err"
rm -rf "$tmp"

echo "== 4장 11: 과제 산출물은 .gitignore, 책 파일은 커밋 대상 =="
if command -v git >/dev/null; then
  tmp="$(mktemp -d)"
  cp .gitignore "$tmp"
  git -C "$tmp" init -q
  for f in my-docs/a.md evalsets/own/team-draft.jsonl \
      evalsets/own/review/team-review.csv cache/own/team-synth.jsonl; do
    git -C "$tmp" check-ignore -q "$f" || { echo "무시 안 됨: $f"; exit 1; }
  done
  for f in evalsets/policy-v1.jsonl evalsets/review/policy-v1-review.csv \
      cache/ch04-synth.jsonl; do
    if git -C "$tmp" check-ignore -q "$f"; then
      echo "책 파일이 무시됨: $f"; exit 1
    fi
  done
  echo "과제 산출물 4개 무시, 책 파일 3개 커밋 대상"
  rm -rf "$tmp"
else
  echo "(git이 없어 .gitignore 확인은 건너뜀)"
fi

echo "== 5장 1: 장 첫 장면, v0가 답 없는 질문에 한 일(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.invented)"
echo "$out"
grep -qF "[v0 답 없음 10문항] 거절 8, 답함 2" <<<"$out"
grep -qF "API 0회" <<<"$out"

q06="올해 연차 8개 남았는데 내년으로 다 넘어가요?"
echo "== 5장 2·3: 질문 하나를 ①·④로, 점수 거절 =="
out="$(nokey uv run python -m ragkit.labs.cite "$q06" --show-prompt)"
echo "$out"
grep -qF "[1] ntc-01 연차 이월 한도 변경 안내" <<<"$out"
grep -qF "  1. 아니요, 다 넘어가지 않습니다.  [1][2]" <<<"$out"
grep -qF "[검사] 문제 없음, 재시도 0회" <<<"$out"
grep -qF "API 0회" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.cite "$q06" --prompt json-first)"
echo "$out"
grep -qF "  2. 따라서 8개는 모두 이월할 수 있습니다.  [1]" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.cite "내일 반차 써도 돼요?" \
  --prompt json-first)"
echo "$out"
grep -qF "[첫 시도(검사 실패)]" <<<"$out"
grep -qF "[검사] 문제 없음, 재시도 1회" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.cite "내일 반차 써도 돼요?" \
  --prompt json --threshold 0.69)"
echo "$out"
grep -qF "[거절] 예, 점수 거절(검색 점수)" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.cite "회사에서 주차 지원 돼요?" \
  --prompt json --threshold 0.69)"
echo "$out"
grep -qF "[거절] 예, 점수 거절(검색 점수)" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 5장 4: 프롬프트 안 넷 × 60문항 =="
out="$(nokey uv run python -m ragkit.labs.prompts)"
echo "$out"
grep -qF "| v0(2장 프롬프트) | - | - | - | 8/10 | 0/50 | 38/40 |" <<<"$out"
grep -qF "| ③ 구조화 출력 | 59/60 | 1 | 0 | 10/10 | 0/50 | 37/40 |" <<<"$out"
grep -qF "| ④ 구조화+결론 먼저 | 58/60 | 2 | 0 | 9/10 | 0/50 | 37/40 |" \
  <<<"$out"
grep -qF "API 0회" <<<"$out"
ls runs/policy-v1/*-ch05-json-first.json runs/policy-v1/*-v0-answers.json

echo "== 5장 5: 실패 사례(인용 번호는 맞는데 청크에 없는 내용) =="
out="$(nokey uv run python -m ragkit.labs.cite_fail)"
echo "$out"
grep -qF "[① 네 번째 검사가 잡은 답] 3개(검사 셋은 통과)" <<<"$out"
test "$(grep -cF "검사: 1번 문장 인용 청크와 겹침 0%" <<<"$out")" = 3
grep -qF "답 첫 문장: 아니요, 다 넘어가지 않습니다. [1][2]" <<<"$out"

echo "== 5장 6: '결론 먼저'(④)와 q04·q06, 50문항 전체 =="
out="$(nokey uv run python -m ragkit.labs.conclusion)"
echo "$out"
grep -qF "③ 구조화 출력 → ④ 구조화+결론 먼저: 3개" <<<"$out"
grep -qF "사실표 맞음 37/40 → 37/40" <<<"$out"

echo "== 5장 7: 점수 거절과 LLM 거절, 임계값·세 칸·1부 최종 =="
out="$(nokey uv run python -m ragkit.labs.threshold)"
echo "$out"
grep -qF "| 0.690 | 8/10 | 5/50 | 통과 ← 고른 값 |" <<<"$out"
grep -qF "[1부 최종] ③ 구조화 출력, LLM만" <<<"$out"
grep -qF "API 0회" <<<"$out"
test -f "$(ls runs/policy-v1/*-ch05-final.json | head -1)"

echo "== 6장 1: 채점기 1차, v0와 1부 최종 60문항(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.grade)"
echo "$out"
grep -qF "judge-v1(해시 " <<<"$out"
grep -qF "[채점 실패] JSON을 두 번 못 읽은 채점 0회" <<<"$out"
grep -qF "API 0회" <<<"$out"
test -f "$(ls runs/policy-v1/*-ch06-judge-final.json | head -1)"

echo "== 6장 2: 사람 라벨 시트(저자 A 8건이 들어 있어 쓰지 않음) =="
sheet=evalsets/review/policy-v1-judge-labels-A.csv
before="$(md5sum "$sheet")"
if out="$(nokey uv run python -m ragkit.labs.label_sheet 2>&1)"; then
  echo "$out"; echo "라벨 든 시트를 다시 쓰면 안 됨"; exit 1
fi
echo "$out"
grep -qF "이미 라벨이 든 시트가 있어" <<<"$out"
test "$before" = "$(md5sum "$sheet")"
test ! -e evalsets/review/policy-v1-judge-labels-B.csv  # 결정 14

echo "== 6장 3: 두 채점기 일치도(Gemini 대 GPT, 캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.agreement --all)"
echo "$out"
grep -qF "[기준] 두 번째 채점자 gpt-6.2-sol(OpenAI)" <<<"$out"
grep -qF "사람 기준(정답)이 아니라 다른 회사 모델(GPT)" <<<"$out"
grep -qF "[② 사람 확인 표본] 저자 A가 매긴 8건" <<<"$out"
grep -qF "judge-v2(해시 069a208012ba)" <<<"$out"
grep -qF "보정 뒤 확인용 20건 정답성: 20건" <<<"$out"
grep -qF "[①-전체] 1부 최종 60문항" <<<"$out"
# 결정 17: κ가 퇴화한 충실도는 판단 보류, 정답성은 κ로
grep -qF "  정답성: 사람 확인 필요" <<<"$out"
grep -qF "  충실도: 판단 보류(근거 없는 답이 표본에 없음)" <<<"$out"
grep -qF "근거: GPT가 16건 모두 '모두 뒷받침' → 한쪽이 한 라벨뿐이라 \
κ는 늘 0(p_e = p_o). 이때 일치율 0.94는 Gemini가 '모두 뒷받침'을 준 \
비율과 같아 판단 근거가 못 됨" <<<"$out"
if grep -qF "쓸 만함" <<<"$out"; then  # 결정 15의 옛 판단
  echo "퇴화한 지표를 일치율로 통과시키면 안 됨"; exit 1
fi
grep -qF "API 0회" <<<"$out"

echo "== 6장 4: 길이 편향 실험(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.length_bias)"
echo "$out"
grep -qF "| 기대 답 대비 정답성(맞음 비율) |" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 6장 5: 1부 최종 점수표(검색+답변) =="
out="$(nokey uv run python -m ragkit.labs.scoreboard)"
echo "$out"
grep -qF "| 검색 | MRR@10 | 50 |" <<<"$out"
grep -qF "| 답변 | 정답성 |" <<<"$out"
grep -qF "| 판단 보류(근거 없는 답이 표본에 없음) |" <<<"$out"
if grep -qF "| 일치도 대기 |" <<<"$out"; then  # 6장 3이 판단을 저장함
  echo "채점 칸이 비면 안 됨"; exit 1
fi
grep -qF "API 0회" <<<"$out"

echo "== 6장 6(상자): Ragas 맞대기, 저장된 결과 재생 =="
if [ "${CHECK_RAGAS:-0}" = 1 ]; then
  uv sync --locked --group ragas
fi
out="$(nokey uv run python -m ragkit.labs.ragas_box)"
echo "$out"
grep -qF "[Ragas] 저장된 결과에서 30건을 읽음" <<<"$out"
grep -qF "| 충실도 |" <<<"$out"
if [ "${CHECK_RAGAS:-0}" = 1 ]; then uv sync --locked; fi

echo "== 7장 1: 핀테크 평가 세트 초안 다시 만들기(캐시 재생, 같은 파일) =="
before="$(md5sum evalsets/fintech-v1-draft.jsonl)"
sheet=evalsets/review/fintech-v1-review
sheet_before="$(md5sum $sheet.csv)"
out="$(nokey uv run python -m ragkit.labs.make_fintech_evalset)"
echo "$out"
grep -qF "[② 합성] gemini-3.8-flash 132회" <<<"$out"
grep -qF "[④ 고르기] 79문항" <<<"$out"
grep -qF "[⑤ 사람 검토] 21문항" <<<"$out"
grep -qF "API 0회" <<<"$out"
test "$before" = "$(md5sum evalsets/fintech-v1-draft.jsonl)"
# 작가 판정이 든 시트는 그대로 두고 빈 시트는 -new로(확인 뒤 지움)
grep -qF "이미 검토한 시트가 있어(판정 21개)" <<<"$out"
test "$sheet_before" = "$(md5sum $sheet.csv)"
rm "$sheet-new.csv" "$sheet-new.md" evalsets/review/fintech-v1-summary-new.md

echo "== 7장 2: 1부 최종을 핀테크에 그대로(기준선 ①) =="
out="$(nokey uv run python -m ragkit.labs.fintech_baseline)"
echo "$out"
grep -qF "1부 read_docs가 읽은 문서 42개(PDF 20개는 건너뜀)" <<<"$out"
grep -qF "| 근거가 PDF | 38 | 0.00 [0.00, 0.00] |" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 3: PDF 글 뽑기 세 방법(키 불필요) =="
out="$(uv run python -m ragkit.labs.pdf_text)"
echo "$out"
grep -qF "여울 정기예금 6개월 연 3.05% 연 0.20%p 연 3.25%  ◀" <<<"$out"
out="$(uv run python -m ragkit.labs.pdf_text --check)"
echo "$out"
grep -qF "| pdfplumber 표 + 행 문장 | 81/81 | 81/81 |" <<<"$out"
grep -qF "지우기 전 35 · 35 → 뒤 0 · 0" <<<"$out"

echo "== 7장 4: 파서 세 칸 + 판정이 갈린 문항 =="
out="$(nokey uv run python -m ragkit.labs.parsers)"
echo "$out"
grep -qF "| pdfplumber 표 |" <<<"$out"
grep -qF "[판정이 갈린 문항]" <<<"$out"
grep -qF "pypdf layout: 틀림 | 답: 기대 값 없음, 옛 값 있음 |" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 4-2: f011 layout 추출 줄과 넣은 청크(그림 7-8) =="
out="$(nokey uv run python -m ragkit.labs.row_mixing)"
echo "$out"
grep -qF "PDF 20개 layout 글의 31%" <<<"$out"
grep -qF "[f011 답] 신용점수 800~899점 구간의 여울 비상금대출 금리는 연 6.3%" \
  <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 5: 표 직렬화 세 방법 + 그림 경로(그림 응답 재생) =="
out="$(nokey uv run python -m ragkit.labs.tables)"
echo "$out"
grep -qF "| (라) 그림 → Markdown 표 |" <<<"$out"
grep -qF "PNG 150dpi, 20쪽" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 6: 청킹 네 방식 × 크기 셋 =="
out="$(nokey uv run python -m ragkit.labs.chunking)"
echo "$out"
test "$(grep -c '^| \(fixed\|sentence\|structure\|semantic\)-' \
  <<<"$out")" = 12
grep -qF "API 0회" <<<"$out"

echo "== 7장 7: 최신 버전만 검색 =="
out="$(nokey uv run python -m ragkit.labs.latest_only)"
echo "$out"
grep -qF "| ⑤ + 최신 버전만 검색 |" <<<"$out"
grep -qF "[인용 이름]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 8: 충실도 표본·라벨 시트(시트가 비어 있으면 같은 파일) =="
sheet=evalsets/review/fintech-v1-judge-labels-A.csv
before="$(md5sum "$sheet" evalsets/review/fintech-v1-judge-sample.json)"
out="$(nokey uv run python -m ragkit.labs.fintech_label_sheet)"
echo "$out"
grep -qF "[바꾼 답] 10건" <<<"$out"
grep -qF "(10건, 비어 있음)" <<<"$out"
test "$before" = \
  "$(md5sum "$sheet" evalsets/review/fintech-v1-judge-sample.json)"

echo "== 7장 9: 시트 A 표본 10건을 세 번째 모델이(Astra, 캐시 재생) =="
astra=evalsets/review/fintech-v1-judge-labels-astra
before="$(md5sum "$sheet" "$astra.csv" "$astra.md")"
out="$(nokey uv run python -m ragkit.labs.fintech_astra_labels)"
echo "$out"
grep -qF "사람 라벨이 아니라 세 번째 모델" <<<"$out"
grep -qF "[집계] 정답성: 맞음 8, 틀림 2" <<<"$out"
grep -qF "API 0회" <<<"$out"
test "$before" = "$(md5sum "$sheet" "$astra.csv" "$astra.md")"

echo "== 7장 10: 충실도 다시 재기(Gemini 대 GPT, ④ Astra 대 둘, 캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.fintech_agreement)"
echo "$out"
grep -qF "judge-v2(해시 069a208012ba)" <<<"$out"
grep -qF "[② 바꾼 답 10건]" <<<"$out"
grep -qF "[④ 세 번째 모델] gpt-6.2-astra가 매긴 10건" <<<"$out"
grep -qF "사람 라벨이 아니라 세 번째 모델" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 7장 11: 7장 점수표 =="
out="$(nokey uv run python -m ragkit.labs.fintech_scoreboard)"
echo "$out"
grep -qF "| 정답성 |" <<<"$out"
grep -qF "[1위 점수 분포]" <<<"$out"
if grep -qF "일치도 대기" <<<"$out"; then  # 7장 10이 판단을 저장함
  echo "채점 칸이 비면 안 됨"; exit 1
fi
grep -qF "API 0회" <<<"$out"

echo "== 7장 12: 동결본(fintech-v1)은 덮어쓰지 않음, 판정이 비면 멈춤 =="
err="$(mktemp)"
if nokey uv run python -m ragkit.labs.freeze_fintech \
    --reviewer 작가 2>"$err"; then
  echo "동결본을 덮어쓰면 안 됨"; exit 1
fi
cat "$err"
grep -qF "이미 동결했습니다" "$err"
rm "$err"
tmp="$(mktemp -d)"
cp -r data evalsets "$tmp"
rm "$tmp"/evalsets/fintech-v1.jsonl "$tmp"/evalsets/fintech-v1.meta.json
# 검토 시트의 판정 칸을 모두 비운 사본(검토 전 상태)
(cd "$tmp" && uv run --project "$here" python -c "
import csv; p = 'evalsets/review/fintech-v1-review.csv'
rows = list(csv.DictReader(open(p, encoding='utf-8-sig')))
for r in rows: r['판정'] = ''
w = csv.DictWriter(open(p, 'w', encoding='utf-8-sig', newline=''), rows[0])
w.writeheader(); w.writerows(rows)")
if (cd "$tmp" && nokey uv run --project "$here" python -m \
      ragkit.labs.freeze_fintech --reviewer 작가) 2>"$tmp/err"; then
  echo "판정 없이 동결하면 안 됨"; exit 1
fi
cat "$tmp/err"
grep -qF "판정이 빠졌거나 틀렸습니다" "$tmp/err"
test ! -e "$tmp/evalsets/fintech-v1.jsonl"
rm -rf "$tmp"

echo "== 7장 13: 문서 앞머리 한 줄만 바꿔도 핀테크 평가를 멈춤(사본에서) =="
tmp="$(mktemp -d)"
cp -r data evalsets "$tmp"
# 앞머리(front matter)만 바꾼다. 4장 docs_hash는 이것을 못 잡았다
sed -i 's/^draft: template/draft: edited/' \
  "$tmp/data/fintech/guide-rates.md"
if (cd "$tmp" && nokey uv run --project "$here" python -m \
      ragkit.labs.fintech_baseline) 2>"$tmp/err"; then
  echo "바뀐 문서로 평가하면 안 됨"; exit 1
fi
cat "$tmp/err"
grep -qF "파일 해시 불일치" "$tmp/err"
rm -rf "$tmp"

echo "== 8장 1: 이름을 물었는데 형제 상품이 위에(벡터 검색, 캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.name_confusion)"
echo "$out"
grep -qF "[형제 상품] f089 체크카드로 국내에서" <<<"$out"
grep -qF "  벡터 1위 0.744 pds-10 여울 체크카드 플러스 상품설명서" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 8장 2: 조항 번호 11문항 가르기(놓침 / 찾고도 틀림) =="
out="$(nokey uv run python -m ragkit.labs.article_split)"
echo "$out"
grep -qF "[벡터 검색(7장 ⑤)] 맞음 9, 놓침 1, 찾고도 틀림 1" <<<"$out"
grep -qF "[하이브리드 RRF] 맞음 10, 놓침 0, 찾고도 틀림 1" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 8장 3: BM25 손 계산(키 불필요) =="
out="$(uv run python -m ragkit.labs.bm25_small)"
echo "$out"
grep -qF "[순위] 0(0.517) > 2(0.318) > 1(0.234)" <<<"$out"

echo "== 8장 4: 한국어 자르기와 공백 분리 실패(키 불필요) =="
out="$(nokey uv run python -m ragkit.labs.tokenize_ko)"
echo "$out"
grep -qF "'대출이자' → ['대출이자']: 걸린 청크 0개" <<<"$out"
grep -qF "'대출 이자' → ['대출', '이자']: 걸린 청크 56개" <<<"$out"

echo "== 8장 5: 사다리·태그별·정답성 세 칸·결정 4(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.keyword_ladder)"
echo "$out"
grep -qF "| 하이브리드 RRF | 0.60 [0.48, 0.72] |" <<<"$out"
grep -qF "→ 2부 기본 검색: 벡터 검색 유지" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 8장 6: k1·b·RRF k 민감도(키 불필요) =="
out="$(nokey uv run python -m ragkit.labs.keyword_params)"
echo "$out"
grep -qF "| 60 | 0.60 | 0.75 |" <<<"$out"

echo "== 8장 7: 3장 import 경로(ragkit.search)가 그대로 =="
uv run python -c "from ragkit.search import dense_search, normalize, top_k"

echo "== 9장 1: 바이 인코더 대 크로스 인코더(f089, 캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.cross_encoder)"
echo "$out"
grep -qF "[질문] f089 체크카드로 국내에서" <<<"$out"
grep -qF "[계산량] 질문 76개 × 청크 124개 = 9,424쌍" <<<"$out"

echo "== 9장 2: 후보 수 × 리랭커 A·B, 결정 6 판정(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.rerank_ladder)"
echo "$out"
grep -qF "[결정 6] 결과 전에 정한 규칙" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 9장 3: LLM 순위 한 칸(캐시 재생, 비용은 prices.toml) =="
out="$(nokey uv run python -m ragkit.labs.llm_rank)"
echo "$out"
grep -qF "  LLM 칸 비용: 76문항 $" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 9장 4: 리랭커가 1위를 바꾼 문항(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.rerank_fail)"
echo "$out"
grep -qF "[1위 맞음·틀림이 바뀐 문항]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 9장 5: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch09-*.jsonl; then
  echo "9장 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 10장 1: 청크에 문맥 붙이기(f099, 캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.add_context)"
echo "$out"
grep -qF "[질문] f099 정기예금 6개월짜리로" <<<"$out"
grep -qF "[색인 비용] 문맥 만들기 124회" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 10장 2: 질문 하나를 세 가지로 고쳐 묻기(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.rewrite_query)"
echo "$out"
grep -qF "[HyDE] 더 든 시간" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 10장 3: 다섯 칸 점수·지연·비용, 결과 전에 정한 판정(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.transform_ladder)"
echo "$out"
grep -qF "[평가 세트] 짧은 질문" <<<"$out"
grep -qF "[판정] 결과 전에 정한 규칙" <<<"$out"
grep -qF "[예상 비용]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 10장 4: HyDE가 망친 문항, 9장이 넘긴 9문항(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.transform_fail)"
echo "$out"
grep -qF "[HyDE가 1위를 망친 문항]" <<<"$out"
grep -qF "[9장이 넘긴 9문항]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 10장 5: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch10-*.jsonl; then
  echo "10장 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 11장 1: 임베딩 모델 네 칸(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.embed_compare)"
echo "$out"
grep -qF "| Gemini 임베딩(2부 기본) | 0.67 [0.55, 0.78] |" <<<"$out"
grep -qF "| bge-m3 | 1,024 |" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 부록 ① 1: 학습 쌍과 누수 검사(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.make_pairs)"
echo "$out"
grep -qF "→ 372쌍" <<<"$out"
grep -qF "걸린 쌍 29개 → 학습에 쓰는 쌍 343개" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 부록 ① 2: 하드 네거티브(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.hard_negatives)"
echo "$out"
grep -qF "(형제 상품)" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 부록 ① 2(참고): 정답과 줄을 공유한 네거티브 거르기(결정 11) =="
out="$(nokey uv run python -m ragkit.labs.hard_negatives --drop-shared)"
echo "$out"
grep -qF "같은 줄을 공유한 네거티브 102개(형제 상품 75 · " <<<"$out"
grep -qF "남은 후보가 없어 학습에서 뺌 0개" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 11장 2·부록 ① 6: 미세조정 전후와 판정(학습 기록 재생) =="
out="$(nokey uv run python -m ragkit.labs.finetune_report)"
echo "$out"
grep -qF "[판정] 결과 전에 정한 규칙(결정 6)" <<<"$out"
grep -qF "→ 2부 최종:" <<<"$out"
grep -qF "[결과를 본 뒤 고친 칸(판정 밖, 참고)]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 부록 ① 5: 평가 질문을 일부러 섞은 칸(학습 기록 재생) =="
out="$(nokey uv run python -m ragkit.labs.leak_check)"
echo "$out"
grep -qF "섞은 평가 질문 67개 중 67개" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 11장 3: 2부 최종 점수표(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.part2_report)"
echo "$out"
grep -qF "[2부 최종 점수표]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 11장 4: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch11-pairs.jsonl cache/ch11-train.json \
    cache/ch11-rerank.jsonl cache/ch11-train-clean.json \
    cache/ch11-rerank-clean.jsonl; then
  echo "11장 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 12장 0: 문서 사본 대조, 11장의 옛 index.py 알림 =="
out="$(uv run python scripts/fetch_k8s_docs.py --check)"  # 다르면 종료 1
echo "$out"
grep -qF "[v1.36] 파일 545개, 해시 84ecc9f53737" <<<"$out"
if [ -e src/ragkit/index.py ]; then
  echo "src/ragkit/index.py(11장)를 지우세요"; exit 1
fi
touch src/ragkit/index.py  # 덮어쓰기로 남은 상태를 잠깐 흉내
err="$(uv run python -c 'import ragkit.index' 2>&1 >/dev/null)"
rm src/ragkit/index.py
grep -qF "[주의] 11장의 src/ragkit/index.py가 남아 있습니다" <<<"$err"

echo "== 12장 1: 3부 기준선과 버전 필터(캐시 재생) =="
out="$(nokey uv run python -m ragkit.labs.part3_baseline)"
echo "$out"
grep -qF "청크 12,113개(structure-500" <<<"$out"
grep -qF "[평가 세트] techdocs-v1: 89문항" <<<"$out"
grep -qF "  버전 v1.35(10문항): 0.00 → 0.60" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 12장 2: 동결한 평가 세트와 지연 측정 질의 묶음 =="
# 질의 묶음은 동결 전 초안으로 만들어 두었다(점수표 밖). 동결 뒤에는
# 질의 벡터 캐시 묶음이 달라 키 없이 다시 만들지 않고 줄 수만 본다
[ "$(wc -l < evalsets/techdocs-v1-latency.jsonl)" = 490 ]
[ "$(wc -l < evalsets/techdocs-v1.jsonl)" = 89 ]
if err="$(nokey uv run python -m ragkit.labs.freeze_techdocs --reviewer 작가 2>&1)"; then
  echo "이미 동결한 세트를 덮어썼습니다"; exit 1
fi
grep -qF "이미 동결했습니다" <<<"$err"

echo "== 12장 3: IVF 사다리(직접판·FAISS) =="
out="$(nokey uv run python -m ragkit.labs.ivf_ladder)"
echo "$out"
grep -qF "| IVF 직접(nlist 110, nprobe 64) | 62% | 0.995 |" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.ivf_ladder --scaled 100000)"
echo "$out"
grep -qF "[속도만] 늘린 벡터 100,000개, nlist 316" <<<"$out"

echo "== 12장 4: HNSW 사다리(직접판·FAISS) =="
out="$(nokey uv run python -m ragkit.labs.hnsw_ladder)"
echo "$out"
grep -qF "| FAISS HNSW(M 32, ef 64) | - | 0.988 |" <<<"$out"

echo "== 12장 5: 규모별 지연·메모리(기록 재생) =="
out="$(nokey uv run python -m ragkit.labs.scale)"
echo "$out"
grep -qF "[기록] cache/ch12-scale.json에 저장된 측정값" <<<"$out"
grep -qF "[결론] 전수 768:" <<<"$out"

echo "== 12장 6: 결과 전에 정한 규칙으로 판정 =="
out="$(nokey uv run python -m ragkit.labs.index_verdict)"
echo "$out"
grep -qF "→ 전수(전수 메모리 37MB)" <<<"$out"
grep -qF "→ FAISS IVF(nlist 1000, nprobe 64)" <<<"$out"
grep -qF "[평가 세트] techdocs-v1" <<<"$out"  # 동결 전이면 -draft
grep -qF "API 0회" <<<"$out"

echo "== 12장 7: Qdrant 로컬로 갈아 끼우기(약 2분) =="
out="$(nokey uv run python -m ragkit.labs.qdrant_swap)"
echo "$out"
grep -qF "[안내] Qdrant 로컬 모드는" <<<"$out"
grep -qF "ANN 재현율@10 1.000" <<<"$out"
grep -qF "brute-force" <<<"$out"

echo "== 12장 8: 실패 사례(사후 필터) =="
out="$(nokey uv run python -m ragkit.labs.filter_fail)"
echo "$out"
grep -qF "[까닭] 청크 94%" <<<"$out"

echo "== 12장 8-2: 권한 필터(검색 안에서 거르면 새는 청크 0) =="
out="$(nokey uv run python -m ragkit.labs.permission)"
echo "$out"
grep -qF "| 신입(전체 공개) | 사전 | 0.0% | 0 | 0 |" <<<"$out"
if grep "| 사전 |" <<<"$out" | grep -vqF "| 사전 | 0.0% | 0 |"; then
  echo "사전 필터에서 권한 밖 청크가 샘"; exit 1
fi

echo "== 12장 9: 인덱스를 나누면 =="
out="$(nokey uv run python -m ragkit.labs.shards)"
echo "$out"
grep -qF "| FAISS 전수 × 4 | 1.000 |" <<<"$out"

echo "== 12장 10: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch12-synth.jsonl cache/ch12-variants.jsonl \
    cache/ch12-answers.jsonl cache/ch12-judge.jsonl \
    cache/ch12-scale.json; then
  echo "12장 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 13장 1: 추적 기록 재생(지연·질문당 비용) =="
out="$(nokey uv run python -m ragkit.labs.latency)"
echo "$out"
grep -qF "[기록] cache/ch13-latency-gemini.jsonl" <<<"$out"
grep -qF "89문항 × 3바퀴 = 267줄" <<<"$out"
grep -qF "| 끝에서 끝까지 |" <<<"$out"
grep -qF "[지연 예산]" <<<"$out"
for p in openai ollama; do
  out="$(nokey uv run python -m ragkit.labs.latency --provider $p)"
  echo "$out"
  grep -qF "[기록] cache/ch13-latency-$p.jsonl" <<<"$out"
done

echo "== 13장 2: 질문 하나 추적(원문 없이 해시만) =="
q="$(head -1 evalsets/techdocs-v1.jsonl | uv run python -c \
  'import json,sys; print(json.load(sys.stdin)["question"])')"
rm -f logs/traces.jsonl
out="$(nokey uv run python -m ragkit.labs.traced "$q")"
echo "$out"
grep -qF '"q_sha": ' <<<"$out"
if grep -qF "$q" logs/traces.jsonl; then
  echo "원문이 트레이스에 남으면 안 됨"; exit 1
fi
nokey uv run python -m ragkit.labs.traced "$q" --keep-text >/dev/null
grep -qF "$q" logs/traces.jsonl

echo "== 13장 3: 실패한 질문 목록과 재생 =="
out="$(nokey uv run python -m ragkit.labs.replay --list)"
echo "$out"
grep -qF "[실패] 267줄 중" <<<"$out"
id="$(grep -A1 '^\[실패\]' <<<"$out" | tail -1 | awk '{print $1}')"
out="$(nokey uv run python -m ragkit.labs.replay "$id")"
echo "$out"
grep -qF "(응답 캐시를 거침)" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 13장 4: 캐시 두 층(적중률·잘못 적중) =="
out="$(nokey uv run python -m ragkit.labs.cache_stream)"
echo "$out"
grep -qF "[흐름] 질의 묶음 490개" <<<"$out"
grep -qF "| 정확 + 의미 0.95 + 버전 키 |" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 13장 5: 공급자 바꾸기 =="
out="$(nokey uv run python -m ragkit.labs.providers)"
echo "$out"
grep -qF "| Gemini(기준선) | gemini-3.5-flash-lite |" <<<"$out"
grep -qF "[한계] 다른 회사 답도 judge-v2" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 13장 6: 결과 전에 정한 규칙으로 운영 판정 =="
out="$(nokey uv run python -m ragkit.labs.ops_verdict)"
echo "$out"
grep -q "^→ " <<<"$out"
grep -qF "[지연 예산]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 13장 7: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch13-latency-*.jsonl cache/ch13-answers-*.jsonl \
    cache/ch13-judge.jsonl; then
  echo "13장 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 14장 1: 법령 원문 sha256 대조(받지 않음) =="
out="$(nokey uv run python scripts/fetch_law.py --check)"
echo "$out"
[ "$(grep -c '일치$' <<<"$out")" = 3 ]

echo "== 14장 2: 조문 단위 청크와 크기 =="
out="$(nokey uv run python -m ragkit.labs.law_chunks)"
echo "$out"
grep -qF "| 묶음 전체 | - | 223 | 13 | 235 |" <<<"$out"
grep -qF "count_tokens 새 호출 0회" <<<"$out"

echo "== 14장 3: 평가 세트 초안 law-v1-draft 재생(그래프 안 씀) =="
before="$(sha256sum evalsets/law-v1-draft.jsonl)"
out="$(nokey uv run python -m ragkit.labs.make_law_evalset)"
echo "$out"
grep -qF "API 0회" <<<"$out"
[ "$(sha256sum evalsets/law-v1-draft.jsonl)" = "$before" ]
# 판정이 든 시트는 그대로이고 빈 시트는 -new로 나온다(확인용, 지움)
rm -f evalsets/review/law-v1-review-new.csv \
  evalsets/review/law-v1-review-new.md \
  evalsets/review/law-v1-summary-new.md

echo "== 14장 3-2: 1차 검토에서 다중 홉이 한 조문으로 풀린 비율 =="
out="$(nokey uv run python -m ragkit.labs.law_review_stats)"
echo "$out"
grep -qF "단일 홉으로 바뀜 25 (62.5%)" <<<"$out"

echo "== 14장 3-3: 다중 홉 2차 후보(추가 묶음) 재생, 1차 판정 보존 =="
before="$(sha256sum evalsets/review/law-v1-review.csv)"
out="$(nokey uv run python -m ragkit.labs.make_law_extra)"
echo "$out"
grep -qF "API 0회" <<<"$out"
[ "$(sha256sum evalsets/review/law-v1-review.csv)" = "$before" ]

echo "== 14장 4: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch14-synth.jsonl cache/ch14-synth2.jsonl cache/ch14-tokens.json \
    cache/ch14-concepts.jsonl cache/ch14-answers.jsonl \
    cache/ch14-judge.jsonl cache/ch14-latency.jsonl \
    evalsets/law-v1* evalsets/review/law-*; then
  echo "14장 캐시에 키 꼴 문자열"; exit 1
fi
if zcat cache/ch14-embed.jsonl.gz \
    | grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}'; then
  echo "14장 임베딩 캐시에 키 꼴 문자열"; exit 1
fi

echo "== 14장 5: 판정 규칙 파일이 결과 전 커밋(60676bf1) 그대로 =="
sha256sum src/ragkit/labs/graph_rules.py | grep -q "^483b1dcb"

echo "== 14장 6: 규칙 그래프·LLM 개념 그래프·검토 시트 =="
before="$(sha256sum evalsets/review/law-graph-review.csv)"
out="$(nokey uv run python -m ragkit.labs.law_graph)"
echo "$out"
grep -qF "간선 327(참조 219, 위임 101, 준용 7)" <<<"$out"
grep -qF "근거 조문 짝 34개: 1홉 28(82%), 2홉 안 30(88%)" <<<"$out"
grep -qF "[검토 시트] evalsets/review/law-graph-review.csv(.md)" <<<"$out"
grep -qF "자동 확인: 문구가 원문에 있음 규칙 50/50, LLM 40/50" <<<"$out"
grep -qF "API 0회" <<<"$out"
[ "$(sha256sum evalsets/review/law-graph-review.csv)" = "$before" ]
rm -f evalsets/review/law-graph-review-new.csv \
  evalsets/review/law-graph-review-new.md

echo "== 14장 7: 칸마다 law-v1 재생(지연·비용 기록) =="
out="$(nokey uv run python -m ragkit.labs.graph_runs)"
echo "$out"
grep -qF "77문항 × 6칸 × 1번 = 462줄" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 14장 8: 점수표와 판정(결과 전에 정한 규칙) =="
out="$(nokey uv run python -m ragkit.labs.graph_verdict)"
echo "$out"
grep -q "^→ 4부 기본: " <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 14장 9: 2홉 실패 장면·고침·15장으로 넘길 문항 =="
out="$(nokey uv run python -m ragkit.labs.graph_fail)"
echo "$out"
grep -qF "간선 0개라 넓히기로 못 돌아옴" <<<"$out"
grep -qF "[15장으로]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 14장 10: 8장 f125를 같은 규칙 그래프로 =="
out="$(nokey uv run python -m ragkit.labs.f125_graph)"
echo "$out"
grep -qF "[그래프 2홉 + 고침]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 14장 11: 온톨로지 제약 검사·질의(검토 시트는 읽기만) =="
before="$(sha256sum evalsets/review/law-graph-review.csv)"
out="$(nokey uv run python -m ragkit.labs.ontology_check)"
echo "$out"
grep -qF "[규칙 간선 327] 강한 제약 위반 6:" <<<"$out"
grep -qF "[LLM 간선(다룸) 761] 강한 제약 위반 3" <<<"$out"
grep -qF "| 규칙 | 경고(위 조문 둘 이상) | 11 | 9 | 39 | 2 |" <<<"$out"
grep -qF "사슬 1: 법:64 → 영:35 → 규칙:11" <<<"$out"
grep -qF "API 0회" <<<"$out"
[ "$(sha256sum evalsets/review/law-graph-review.csv)" = "$before" ]

echo "== 15장 1: 판정 규칙 파일이 결과 전 커밋(760ddc05) 그대로 =="
sha256sum src/ragkit/labs/ch15_rules.py | grep -q "^5207267c"

echo "== 15장 2: 다섯 칸 재생(지연·비용·호출 수 기록) =="
out="$(nokey uv run python -m ragkit.labs.ch15_runs)"
echo "$out"
grep -qF "새 칸 3개 × 3바퀴 = 693줄" <<<"$out"
grep -qF "API 0회" <<<"$out"
# 기록이 다 찬 채 --fresh: 잴 문항이 없어 키 없이 0줄 + 안내
out="$(nokey uv run python -m ragkit.labs.ch15_runs --fresh --run 3)"
echo "$out" | tail -3
grep -qF "[측정] 3바퀴 0줄" <<<"$out"
grep -qF "[건너뜀] 이미 잰 기록이 있어 건너뜀" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 15장 3: 점수표·판정·다섯 문항·비용 =="
out="$(nokey uv run python -m ragkit.labs.ch15_verdict)"
echo "$out"
grep -q "^→ 4부 기본: " <<<"$out"
grep -qF "[14장이 넘긴 다섯 문항]" <<<"$out"
grep -qF "API 0회" <<<"$out"

if grep -q '"done": true' cache/ch15-position-plan.json; then
  echo "== 15장 4: 근거 위치 실험(보고만) =="
  out="$(nokey uv run python -m ragkit.labs.position)"
  echo "$out"
  grep -qF "| 가운데 |" <<<"$out"
  grep -qF "API 0회" <<<"$out"
else
  echo "(15장 4: 위치 실험이 끝까지 돌지 않아 건너뜀, _output/NOT_RUN.md)"
fi

echo "== 15장 5: 에이전트 실행 기록·실패 장면 =="
out="$(nokey uv run python -m ragkit.labs.agent_steps)"
echo "$out"
grep -qF "[에이전트 + 그래프] 77문항" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.agent_fail)"
echo "$out"
grep -qF "[고른 문항]" <<<"$out"
grep -qF "API 0회" <<<"$out"

echo "== 15장 6: 결과 파일에 키 꼴 문자열이 없다 =="
if grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}' \
    cache/ch15-*.jsonl cache/ch15-*.json; then
  echo "15장 캐시에 키 꼴 문자열"; exit 1
fi
# 임베딩 캐시는 벡터(float16 base64 글, output 칸)를 빼고 본다. 무작위
# base64 글에 'AIza…' 꼴이 우연히 한 번 들어 있다(211번째 줄, 키 아님)
if zcat cache/ch15-embed.jsonl.gz | python3 -c "
import json, sys
for line in sys.stdin:
    row = json.loads(line)
    row.pop('output')
    print(json.dumps(row, ensure_ascii=False))" \
    | grep -qE 'AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}'; then
  echo "15장 임베딩 캐시에 키 꼴 문자열"; exit 1
fi
# 지연 기록에는 질문 원문이 없다(해시만)
! grep -q '"question"' cache/ch15-latency.jsonl
! grep -q '"question"' cache/ch15-router-latency.jsonl

echo "== 15장 7: Adaptive 라우터(보고용·판정 밖, 규칙 확정 뒤 더한 칸) =="
sha256sum src/ragkit/router.py | grep -q "^c82e3b4d"
out="$(nokey uv run python -m ragkit.labs.ch15_router)"
echo "$out"
grep -qF "보고용(판정 밖)" <<<"$out"
grep -qF "분류 정확도 40/77 = 52%" <<<"$out"
grep -qF "[경로] 기본 RAG 34, 에이전트 43문항" <<<"$out"
grep -qF "API 0회" <<<"$out"
out="$(nokey uv run python -m ragkit.labs.ch15_router --fresh)"
echo "$out"
grep -qF "[측정] 분류 0회" <<<"$out"
grep -qF "[건너뜀] 이미 잰 기록이 있어 건너뜀" <<<"$out"
grep -qF "API 0회" <<<"$out"

if [ "${CHECK_LATENCY:-0}" = 1 ]; then
  echo "== 13장(선택): 기준선 지연을 이 PC·키로 다시 잼 =="
  keep="$(mktemp)"
  cp cache/ch13-latency-gemini.jsonl "$keep"
  uv run python -m ragkit.labs.latency --fresh
  cp "$keep" cache/ch13-latency-gemini.jsonl  # 책의 기록은 그대로
else
  echo "(CHECK_LATENCY=1이 아니라 지연 다시 재기는 건너뜀)"
fi

if [ "${CHECK_SCALE:-0}" = 1 ]; then
  echo "== 12장(선택): 규모별 지연을 이 CPU로 다시 잼 =="
  cp cache/ch12-scale.json "$tmp/ch12-scale.json"
  nokey uv run python -m ragkit.labs.scale --fresh
  cp "$tmp/ch12-scale.json" cache/ch12-scale.json  # 책의 기록은 그대로
else
  echo "(CHECK_SCALE=1이 아니라 규모별 지연 다시 재기는 건너뜀)"
fi

if [ "${CHECK_FINETUNE:-0}" = 1 ]; then
  echo "== 부록 ①(선택): 이 CPU로 다시 학습(약 45분, 모델 약 1GB) =="
  uv sync --locked --group finetune
  nokey uv run python -m ragkit.labs.train_embed
  nokey uv run python -m ragkit.labs.train_reranker
  nokey uv run python -m ragkit.labs.train_embed --leak
  nokey uv run python -m ragkit.labs.train_embed --drop-shared
  nokey uv run python -m ragkit.labs.train_reranker --drop-shared
  nokey uv run python -m ragkit.labs.finetune_report
  uv sync --locked
else
  echo "(CHECK_FINETUNE=1이 아니라 미세조정 다시 학습은 건너뜀)"
fi

if [ "${CHECK_GPT:-0}" = 1 ]; then
  echo "== 6장 3(선택): GPT 실제 호출 1회 =="
  uv sync --locked --group gpt
  uv run pytest -q -m live_gpt  # 키가 없으면 건너뜀
  uv sync --locked
fi

if [ "${CHECK_OPEN:-0}" = 1 ]; then
  echo "== 3장 8(선택): bge-m3 =="
  uv sync --locked --group open
  out="$(nokey uv run python -m ragkit.labs.bge_m3)"
  echo "$out"
  grep -q "1024차원" <<<"$out"
  echo "== 9장(선택): 리랭커 A를 이 CPU로 실제로(f089 한 문항) =="
  out="$(nokey uv run python -m ragkit.labs.cross_encoder --live)"
  echo "$out"
  grep -qF "[질문] f089" <<<"$out"
  uv sync --locked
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
