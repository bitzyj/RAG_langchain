"""配置读取模块。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


RETRIEVAL_MODES = {"vector", "bm25", "hybrid"}


def _read_int_env(name: str, default: int) -> int:
    value = os.getenv(name, str(default))

    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} 必须是整数。") from error


def _read_optional_int_env(name: str) -> int | None:
    value = os.getenv(name, "").strip()

    if not value:
        return None

    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} 必须是整数。") from error


def _default_embedding_batch_size(model: str) -> int:
    """按模型给一个更安全的默认批量大小。"""

    if model == "text-embedding-v4":
        return 10

    if model == "text-embedding-v1":
        return 25

    return 16


@dataclass(frozen=True)
class Settings:
    """项目运行所需配置。"""

    project_root: Path
    documents_dir: Path
    vector_store_dir: Path
    prompt_path: Path
    llm_api_key: str
    llm_base_url: str
    chat_model: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    embedding_batch_size: int
    embedding_dimensions: int | None
    chunk_size: int
    chunk_overlap: int
    top_k: int
    retrieval_mode: str
    retrieval_candidate_k: int
    rrf_k: int
    rrf_vector_weight: float
    rrf_bm25_weight: float


def _read_float_env(name: str, default: float) -> float:
    value = os.getenv(name, str(default))

    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} 必须是数字。") from error


def validate_settings(settings: Settings) -> None:
    """检查配置值是否合理。"""

    if settings.retrieval_mode not in RETRIEVAL_MODES:
        raise ValueError("RAG_RETRIEVAL_MODE 必须是 vector、bm25 或 hybrid。")

    if settings.retrieval_candidate_k <= 0:
        raise ValueError("RAG_RETRIEVAL_CANDIDATE_K 必须大于 0。")

    if settings.rrf_k <= 0:
        raise ValueError("RAG_RRF_K 必须大于 0。")

    if settings.rrf_vector_weight < 0 or settings.rrf_bm25_weight < 0:
        raise ValueError("RRF 权重不能小于 0。")

    if settings.rrf_vector_weight == 0 and settings.rrf_bm25_weight == 0:
        raise ValueError("RRF 两路权重不能同时为 0。")


def load_settings() -> Settings:
    """从 .env 和环境变量读取配置。"""

    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    embedding_model = os.getenv("EMBEDDING_MODEL", "demo-hash-embedding").strip()

    settings = Settings(
        project_root=project_root,
        documents_dir=project_root / "data" / "documents",
        vector_store_dir=project_root / "data" / "vector_store",
        prompt_path=project_root / "prompts" / "rag_answer.txt",
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.minimaxi.com/v1").rstrip("/"),
        chat_model=os.getenv("LLM_CHAT_MODEL", "MiniMax-M2.7"),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", os.getenv("DASHSCOPE_API_KEY", "")),
        embedding_base_url=os.getenv(
            "EMBEDDING_BASE_URL",
            "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding",
        ).rstrip("/"),
        embedding_model=embedding_model,
        embedding_batch_size=_read_int_env(
            "EMBEDDING_BATCH_SIZE",
            _default_embedding_batch_size(embedding_model),
        ),
        embedding_dimensions=_read_optional_int_env("EMBEDDING_DIMENSIONS"),
        chunk_size=_read_int_env("RAG_CHUNK_SIZE", 500),
        chunk_overlap=_read_int_env("RAG_CHUNK_OVERLAP", 80),
        top_k=_read_int_env("RAG_TOP_K", 3),
        retrieval_mode=os.getenv("RAG_RETRIEVAL_MODE", "hybrid").strip().lower(),
        retrieval_candidate_k=_read_int_env("RAG_RETRIEVAL_CANDIDATE_K", 20),
        rrf_k=_read_int_env("RAG_RRF_K", 60),
        rrf_vector_weight=_read_float_env("RAG_RRF_VECTOR_WEIGHT", 0.3),
        rrf_bm25_weight=_read_float_env("RAG_RRF_BM25_WEIGHT", 0.7),
    )

    validate_settings(settings)
    return settings
