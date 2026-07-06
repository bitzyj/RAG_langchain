"""使用 LangChain Document 加载本地知识库文档。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(documents_dir: Path) -> list[Document]:
    """读取 data/documents 下的 txt/md 文件。"""

    if not documents_dir.exists():
        raise FileNotFoundError(f"知识库目录不存在：{documents_dir}")

    documents: list[Document] = []

    for path in sorted(documents_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "source_file": path.name,
                    "title": path.stem,
                },
            )
        )

    return documents
