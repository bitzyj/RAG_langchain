"""评测 LangChain FAISS 向量检索效果。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.rag_chain import LangChainRAGPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测 LangChain RAG 检索。")
    parser.add_argument("--dataset", type=Path, default=Path("eval/retrieval_eval.jsonl"))
    parser.add_argument("--retrieval-mode", choices=["vector", "bm25", "hybrid"], default=None)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--output", type=Path, default=Path("reports") / "langchain_hybrid_0505.json")
    parser.add_argument("--rebuild-index", action="store_true", help="评测前重新建立 FAISS 索引。")
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    cases: list[dict] = []

    with path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()

            if line:
                cases.append(json.loads(line))

    return cases


def relevant_chunk_ids(case: dict, all_chunks) -> set[str]:
    source_file = case["source_file"]
    anchors = [item["anchor"] for item in case.get("evidence", [])]
    ids: set[str] = set()

    for chunk in all_chunks:
        if chunk.metadata.get("source_file") != source_file:
            continue

        if any(anchor in chunk.page_content for anchor in anchors):
            ids.add(chunk.metadata["chunk_id"])

    return ids


def calculate_metrics(retrieved_ids: list[str], relevant_ids: set[str], k_values: list[int]) -> dict[str, float]:
    metrics: dict[str, float] = {}

    for k in k_values:
        top_ids = retrieved_ids[:k]
        hit_count = sum(1 for chunk_id in top_ids if chunk_id in relevant_ids)
        metrics[f"hit@{k}"] = 1.0 if hit_count else 0.0
        metrics[f"precision@{k}"] = hit_count / k
        metrics[f"recall@{k}"] = hit_count / len(relevant_ids) if relevant_ids else 0.0

        first_rank = next(
            (rank for rank, chunk_id in enumerate(top_ids, start=1) if chunk_id in relevant_ids),
            None,
        )
        metrics[f"mrr@{k}"] = 1 / first_rank if first_rank else 0.0

    return metrics


def main() -> None:
    args = parse_args()
    settings = load_settings()

    if args.retrieval_mode:
        settings = replace(settings, retrieval_mode=args.retrieval_mode)

    pipeline = LangChainRAGPipeline(settings)

    if settings.retrieval_mode != "bm25" and (args.rebuild_index or not pipeline.index_dir.exists()):
        print("正在建立 LangChain FAISS 索引...")
        pipeline.index_documents()

    cases = load_cases(PROJECT_ROOT / args.dataset if not args.dataset.is_absolute() else args.dataset)
    all_chunks = pipeline.build_documents()
    relevant_by_case = {case["id"]: relevant_chunk_ids(case, all_chunks) for case in cases}
    max_k = max(args.k)
    retriever = pipeline.build_retriever(k=max_k)

    per_case: list[dict] = []
    latencies: list[float] = []

    for case in cases:
        started_at = time.perf_counter()
        results = retriever.invoke(case["question"])
        latency_ms = (time.perf_counter() - started_at) * 1000
        latencies.append(latency_ms)

        retrieved_ids = [document.metadata["chunk_id"] for document in results]
        metrics = calculate_metrics(retrieved_ids, relevant_by_case[case["id"]], args.k)
        per_case.append(
            {
                "id": case["id"],
                "metrics": metrics,
                "retrieved": retrieved_ids,
                "relevant": sorted(relevant_by_case[case["id"]]),
                "latency_ms": latency_ms,
            }
        )

    aggregate: dict[str, float] = {}

    for k in args.k:
        for name in ("hit", "precision", "recall", "mrr"):
            key = f"{name}@{k}"
            aggregate[key] = sum(item["metrics"][key] for item in per_case) / len(per_case)

    report = {
        "embedding_model": settings.embedding_model,
        "retrieval_mode": settings.retrieval_mode,
        "retrieval_candidate_k": settings.retrieval_candidate_k,
        "rrf_k": settings.rrf_k,
        "rrf_vector_weight": settings.rrf_vector_weight,
        "rrf_bm25_weight": settings.rrf_bm25_weight,
        "case_count": len(cases),
        "chunk_count": len(all_chunks),
        "k_values": args.k,
        "aggregate": aggregate,
        "latency_ms": {
            "average": sum(latencies) / len(latencies),
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[int(len(latencies) * 0.95) - 1],
        },
        "per_case": per_case,
    }

    output_path = PROJECT_ROOT / args.output if not args.output.is_absolute() else args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== LangChain RAG 检索评测结果 ===")
    print(f"Embedding 模型：{settings.embedding_model}")
    print(f"检索模式：{settings.retrieval_mode}")
    print(f"Chunks / 问题：{len(all_chunks)} / {len(cases)}")
    print("\nK    Hit      Precision  Recall    MRR")

    for k in args.k:
        print(
            f"{k:<4} "
            f"{aggregate[f'hit@{k}']:<8.4f} "
            f"{aggregate[f'precision@{k}']:<10.4f} "
            f"{aggregate[f'recall@{k}']:<9.4f} "
            f"{aggregate[f'mrr@{k}']:.4f}"
        )

    missed = [item["id"] for item in per_case if item["metrics"][f"hit@{max_k}"] == 0]
    print(f"\nTop-{max_k} 完全未命中：{', '.join(missed) if missed else '无'}")
    print(f"完整 JSON 报告：{output_path}")


if __name__ == "__main__":
    main()
