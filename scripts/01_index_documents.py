"""建立 LangChain FAISS 向量索引。"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.rag_chain import LangChainRAGPipeline  # noqa: E402


def main() -> None:
    pipeline = LangChainRAGPipeline(load_settings())
    chunk_count = pipeline.index_documents()
    print(f"索引建立完成，chunks={chunk_count}")


if __name__ == "__main__":
    main()
