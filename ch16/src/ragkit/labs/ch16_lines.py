"""16장: 같은 기능 범위(청킹·임베딩·검색·생성)의 코드 줄 수 세기.

uv run python -m ragkit.labs.ch16_lines

함수·클래스 단위로 세고, 빈 줄·주석 줄·문서 문자열은 뺀다.
PDF 읽기(parse)와 평가(eval·judge)는 양쪽 다 같은 것을 쓰므로 세지
않는다. 응답 캐시(cache.py, framework_port의 캐시 두 클래스)도 뺀다.
"""

import ast
from importlib.resources import files

# 직접 짠 2부 최종이 쓰는 함수(조항 구조 청킹·접두어 임베딩·전수 벡터
# 검색·최신 버전만·③ 구조화 출력과 검사)
DIRECT = {
    "chunk.py": ("split", "section_at", "page_at", "make_chunk",
                 "sentences", "packed", "units", "structure_spans",
                 "split_unit", "embed_by_doc", "embed_chunks"),
    "llm.py": ("add_task_prefix", "GeminiLLM.embed",
               "GeminiLLM.embed_text", "GeminiLLM.generate"),
    "search/dense.py": ("normalize", "top_k", "dense_search"),
    "eval/harness.py": ("question_matrix", "retrieve"),
    "labs/fintech.py": ("latest",),
    "generate.py": ("Sentence", "Answer", "marks", "unique", "gen_config",
                    "number_chunks", "rules", "build_prompt",
                    "parse_json", "citation_problems", "pairs",
                    "overlap", "overlap_problems", "read_reply",
                    "answer_with_citations"),
}
# LangChain 판에서 새로 짠 것(기본값·맞춤 칸 공용)
PORT = {
    "framework_port/documents.py": ("to_documents", "splitter",
                                    "split_documents", "piece_id",
                                    "to_chunk", "is_latest"),
    "framework_port/chat.py": ("chat_model",),
    "framework_port/embeddings.py": ("CachedEmbeddings.text_to_send",),
    "framework_port/chain.py": ("Port", "build"),
}
# LangChain 맞춤 칸이 ragkit에서 그대로 가져다 쓰는 것(프롬프트·검사)
REUSED = {
    "llm.py": ("add_task_prefix",),
    "generate.py": ("Sentence", "Answer", "marks", "unique",
                    "number_chunks", "rules", "build_prompt",
                    "parse_json", "citation_problems", "pairs",
                    "overlap", "overlap_problems", "read_reply"),
}


def count(scope: dict[str, tuple[str, ...]]) -> int:
    return sum(count_file(path, names) for path, names in scope.items())


def count_file(path: str, names: tuple[str, ...]) -> int:
    source = files("ragkit").joinpath(path).read_text("utf-8")
    tree = ast.parse(source)
    lines = source.splitlines()
    total = 0
    for name in names:
        node = find(tree, name)
        if node is None:
            raise ValueError(f"{path}에 {name}이 없습니다")
        total += code_lines(node, lines)
    return total


def find(tree: ast.Module, dotted: str):
    """"Class.method"나 "function" 이름으로 노드를 찾는다."""
    body = tree.body
    node = None
    for part in dotted.split("."):
        node = next((n for n in body if getattr(n, "name", None) == part),
                    None)
        if node is None:
            return None
        body = getattr(node, "body", [])
    return node


def code_lines(node, lines: list[str]) -> int:
    """빈 줄·주석 줄·문서 문자열을 뺀 줄 수(장식자 포함)."""
    start = min([node.lineno] + [d.lineno for d in
                                 getattr(node, "decorator_list", [])])
    skip = docstring_lines(node)
    n = 0
    for no in range(start, node.end_lineno + 1):
        text = lines[no - 1].strip()
        if text and not text.startswith("#") and no not in skip:
            n += 1
    return n


def docstring_lines(node) -> set[int]:
    """노드와 그 안 함수들의 문서 문자열이 차지하는 줄 번호."""
    out = set()
    for inner in ast.walk(node):
        body = getattr(inner, "body", None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(
                getattr(first, "value", None), ast.Constant) and \
                isinstance(first.value.value, str):
            out |= set(range(first.lineno, first.end_lineno + 1))
    return out


def main() -> None:
    direct, port, reused = count(DIRECT), count(PORT), count(REUSED)
    print("[코드 줄 수] 청킹·임베딩·검색·생성만(빈 줄·주석·문서 문자열 "
          "뺌, 파싱·평가·캐시 뺌)")
    print("| 판 | 새로 짠 줄 | ragkit에서 가져다 쓴 줄 | 합 |")
    print("|---|---|---|---|")
    print(f"| 직접(2부 최종) | {direct} | - | {direct} |")
    print(f"| LangChain 판 | {port} | {reused} | {port + reused} |")
    print("  LangChain 판의 가져다 쓴 줄은 맞춤 칸의 프롬프트·형식 검사"
          "(5장 generate.py)와 임베딩 접두어(3장). 기본값 칸은 쓰지 "
          "않는다")


if __name__ == "__main__":
    main()
