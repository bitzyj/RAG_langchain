"""LangChain 文本切分模块。"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """使用 LangChain RecursiveCharacterTextSplitter 切分文档。"""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", "。", "；", "，", ",", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        source_file = chunk.metadata.get("source_file", "unknown")
        chunk.metadata["chunk_id"] = f"{source_file}::chunk-{index}"

    return chunks
