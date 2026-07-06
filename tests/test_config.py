from __future__ import annotations

from dataclasses import replace
import unittest

from app.config import load_settings, validate_settings


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings()

    def test_rejects_unknown_retrieval_mode(self) -> None:
        bad_settings = replace(self.settings, retrieval_mode="semantic")

        with self.assertRaisesRegex(ValueError, "RAG_RETRIEVAL_MODE"):
            validate_settings(bad_settings)

    def test_rejects_non_positive_candidate_k(self) -> None:
        bad_settings = replace(self.settings, retrieval_candidate_k=0)

        with self.assertRaisesRegex(ValueError, "RAG_RETRIEVAL_CANDIDATE_K"):
            validate_settings(bad_settings)

    def test_rejects_zero_hybrid_weights(self) -> None:
        bad_settings = replace(
            self.settings,
            rrf_vector_weight=0,
            rrf_bm25_weight=0,
        )

        with self.assertRaisesRegex(ValueError, "RRF"):
            validate_settings(bad_settings)


if __name__ == "__main__":
    unittest.main()
