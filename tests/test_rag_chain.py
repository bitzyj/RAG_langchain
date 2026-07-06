from __future__ import annotations

import unittest

from langchain_core.documents import Document

from app.rag_chain import format_documents, tokenize_for_bm25


class RagChainTests(unittest.TestCase):
    def test_format_documents_includes_source_and_chunk_id(self) -> None:
        document = Document(
            page_content="RAG 通常包含加载、切分、向量化、检索和生成。",
            metadata={
                "source_file": "demo.txt",
                "chunk_id": "demo.txt::chunk-1",
            },
        )

        text = format_documents([document])

        self.assertIn("demo.txt", text)
        self.assertIn("demo.txt::chunk-1", text)
        self.assertIn("RAG 通常包含", text)

    def test_tokenize_for_bm25_keeps_chinese_and_english_terms(self) -> None:
        tokens = tokenize_for_bm25("向量检索和 BM25 混合召回")

        self.assertIn("向量", tokens)
        self.assertIn("BM25", tokens)
        self.assertIn("混合", tokens)


if __name__ == "__main__":
    unittest.main()
