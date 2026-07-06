"""命令行问答。"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.rag_chain import LangChainRAGPipeline  # noqa: E402


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()

    if not question:
        question = input("请输入问题：").strip()

    if not question:
        raise ValueError("问题不能为空。")

    pipeline = LangChainRAGPipeline(load_settings())
    answer, citations = pipeline.answer(question)

    print("\n=== 回答 ===")
    print(answer)
    print("\n=== 引用 ===")

    for index, document in enumerate(citations, start=1):
        print(f"{index}. {document.metadata.get('source_file')} / {document.metadata.get('chunk_id')}")


if __name__ == "__main__":
    main()
