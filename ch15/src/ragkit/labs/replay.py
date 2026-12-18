"""실패한 질문을 같은 입력으로 다시 돌린다(13장).

uv run python -m ragkit.labs.replay --list           # 실패·느린 질문
uv run python -m ragkit.labs.replay <trace_id>       # 그 질문 다시
uv run python -m ragkit.labs.replay <trace_id> --live  # 실제로 다시(키)

트레이스에는 질문 원문 대신 해시만 있다. 원문은 ① 그 줄에 원문이
있으면(--keep-text로 남긴 줄) 그것, ② 없으면 평가 세트·질의 묶음에서
해시가 같은 질문을 찾는다. 운영에서 들어온 질문이라면 원문을 따로
안전하게 보관해 두어야 다시 재생할 수 있다. 다시 돌릴 때는 그 줄의
공급자와 같은 설정(설정 해시를 대조)으로 돌린다. 기본은 응답 캐시를
거치고(키 없이, 저장해 둔 답), --live면 캐시 없이 실제로 부른다.
"""

import argparse
from pathlib import Path

from ragkit.eval.evalset import load_evalset
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_runs import read_latency_set
from ragkit.labs.ops import PROVIDERS, pipeline, record_path
from ragkit.labs.techdocs import NAME, prepare
from ragkit.obs import FAILED, Tracer, question_hash, read_traces, stage

SLOWEST = 3


def summary(row: dict) -> str:
    gen = stage(row, "generate")
    return (f"{row['trace_id']} {row['provider']} {row['status']} "
            f"{row['ms']:,.0f}ms(생성 {gen['ms']:,.0f}ms, 호출 "
            f"{gen.get('calls', 0)}번)")


def list_rows(rows: list[dict]) -> None:
    failed = [r for r in rows if r["status"] in FAILED]
    print(f"[실패] {len(rows)}줄 중 {len(failed)}줄(형식 실패·오류)")
    for r in failed:
        print(f"  {summary(r)}")
    print(f"[가장 느린 {SLOWEST}줄]")
    for r in sorted(rows, key=lambda r: -r["ms"])[:SLOWEST]:
        print(f"  {summary(r)}")


def find_text(row: dict) -> str:
    if row.get("question"):
        return row["question"]
    known = [i.question for i in load_evalset(NAME)[0]]
    known += [r["question"] for r in read_latency_set()]
    for text in known:
        if question_hash(text) == row["q_sha"]:
            return text
    raise SystemExit("원문을 찾지 못했습니다(해시만 있음). 운영 질문이면 "
                     "--keep-text로 남긴 줄이나 따로 보관한 원문이 필요")


def replay(row: dict, live: bool) -> None:
    text = find_text(row)
    setup = prepare()
    p = pipeline(setup, row["provider"], Tracer(), live=live)
    if p.config != row["config"]:
        print(f"[주의] 설정 해시가 다릅니다({row['config']} → "
              f"{p.config}). 같은 입력으로 재생한 것이 아닙니다")
    with friendly_errors():
        answer, new = p.ask(text)
    print(f"[원래] {summary(row)}")
    how = "캐시 없이 실제로 부름" if live else "응답 캐시를 거침"
    print(f"[다시] {summary(new)}({how})")
    print(f"[질문] {text}")
    print(f"[답] {answer.text()}")
    if answer.problems:
        print(f"[검사에 걸린 것] {', '.join(answer.problems)}")
        print(f"[모델이 준 글] {answer.raw[:300]}")
    print_cost(setup.log)


def main() -> None:
    parser = argparse.ArgumentParser(description="실패한 질문 재생")
    parser.add_argument("trace_id", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--provider", choices=PROVIDERS,
                        default="gemini", help="읽을 기록(공급자)")
    parser.add_argument("--file", type=Path, help="트레이스 파일")
    parser.add_argument("--live", action="store_true",
                        help="응답 캐시 없이 실제로 부른다(키 필요)")
    args = parser.parse_args()
    path = args.file or record_path(args.provider)
    rows = read_traces(path)
    print(f"[트레이스] {path} {len(rows)}줄")
    if args.list or not args.trace_id:
        list_rows(rows)
        return
    found = [r for r in rows if r["trace_id"] == args.trace_id]
    if not found:
        raise SystemExit(f"trace_id를 찾지 못했습니다: {args.trace_id}")
    replay(found[0], args.live)


if __name__ == "__main__":
    main()
