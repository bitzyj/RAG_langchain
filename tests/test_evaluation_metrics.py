from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "03_evaluate_retrieval.py"


def load_evaluation_module():
    spec = importlib.util.spec_from_file_location("evaluate_retrieval", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载评测脚本。")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvaluationMetricsTests(unittest.TestCase):
    def test_calculate_metrics(self) -> None:
        module = load_evaluation_module()

        metrics = module.calculate_metrics(
            retrieved_ids=["chunk-a", "chunk-b", "chunk-c"],
            relevant_ids={"chunk-b"},
            k_values=[1, 3],
        )

        self.assertEqual(metrics["hit@1"], 0.0)
        self.assertEqual(metrics["hit@3"], 1.0)
        self.assertAlmostEqual(metrics["precision@3"], 1 / 3)
        self.assertEqual(metrics["recall@3"], 1.0)
        self.assertEqual(metrics["mrr@3"], 0.5)


if __name__ == "__main__":
    unittest.main()
