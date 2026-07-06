from __future__ import annotations

from dataclasses import replace
import unittest

from app.config import load_settings
from app.embeddings import DashScopeEmbeddings


class DashScopeEmbeddingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings()

    def test_teaching_embedding_does_not_need_api_key(self) -> None:
        settings = replace(
            self.settings,
            embedding_model="demo-hash-embedding",
            embedding_api_key="",
        )
        embeddings = DashScopeEmbeddings(settings)

        vectors = embeddings.embed_documents(["RAG 检索", ""])

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 512)
        self.assertEqual(len(vectors[1]), 512)

    def test_embed_query_uses_teaching_embedding(self) -> None:
        settings = replace(self.settings, embedding_model="demo-hash-embedding")
        embeddings = DashScopeEmbeddings(settings)

        vector = embeddings.embed_query("什么是混合检索？")

        self.assertEqual(len(vector), 512)

    def test_extract_vectors_sorts_by_text_index(self) -> None:
        embeddings = DashScopeEmbeddings(self.settings)
        response = {
            "output": {
                "embeddings": [
                    {"text_index": 1, "embedding": [0.2, 0.3]},
                    {"text_index": 0, "embedding": [0.0, 0.1]},
                ]
            }
        }

        self.assertEqual(
            embeddings._extract_vectors(response),
            [[0.0, 0.1], [0.2, 0.3]],
        )

    def test_extract_vectors_rejects_invalid_response(self) -> None:
        embeddings = DashScopeEmbeddings(self.settings)

        with self.assertRaisesRegex(RuntimeError, "output"):
            embeddings._extract_vectors({"unexpected": {}})


if __name__ == "__main__":
    unittest.main()
