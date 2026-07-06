"""离线 smoke test。

这个脚本不调用外部 embedding 或聊天模型 API。
它临时使用 demo-hash-embedding 建立 FAISS 索引，然后执行一次 hybrid 检索，
用于快速确认 LangChain RAG 主链路没有被改坏。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.rag_chain import LangChainRAGPipeline  # noqa: E402


def main() -> None:
    settings = replace(
        load_settings(),
        embedding_model="demo-hash-embedding",
        retrieval_mode="hybrid",
        retrieval_candidate_k=20,
        rrf_vector_weight=0.3,
        rrf_bm25_weight=0.7,
    )
    pipeline = LangChainRAGPipeline(settings)

    print("正在使用 demo-hash-embedding 建立离线测试索引...")
    chunk_count = pipeline.index_documents()

    question = "RAG系统由哪些核心组件构成？"
    documents = pipeline.retrieve(question)

    print(f"chunks={chunk_count}")
    print(f"question={question}")
    print("\nTop citations:")

    for index, document in enumerate(documents, start=1):
        print(
            f"{index}. {document.metadata.get('source_file')} / "
            f"{document.metadata.get('chunk_id')}"
        )

    print("\nSmoke test passed.")
    print("如果后续要使用真实 DashScope embedding，请重新运行 scripts\\01_index_documents.py。")


if __name__ == "__main__":
    main()
