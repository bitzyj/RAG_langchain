"""LangChain RAG 主流程。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import jieba
try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover - 兼容新版 langchain-classic 拆包
    from langchain_classic.retrievers import EnsembleRetriever

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from app.config import Settings
from app.document_loader import load_documents
from app.embeddings import DashScopeEmbeddings
from app.llm import ChatClient
from app.text_splitter import split_documents


def format_documents(documents: list[Document]) -> str:
    """把检索结果格式化为 Prompt 上下文。"""

    parts: list[str] = []

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata
        parts.append(
            f"[资料 {index}]\n"
            f"来源：{metadata.get('source_file', 'unknown')}\n"
            f"片段ID：{metadata.get('chunk_id', 'unknown')}\n"
            f"内容：{document.page_content}"
        )

    return "\n\n".join(parts)


def tokenize_for_bm25(text: str) -> list[str]:
    """给 LangChain BM25Retriever 使用的中文分词函数。"""

    return [token.strip() for token in jieba.lcut(text) if token.strip()]


class TopKRetriever(BaseRetriever):
    """限制底层 retriever 的最终返回数量。"""

    retriever: BaseRetriever
    k: int

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        return self.retriever.invoke(query, config={"callbacks": run_manager.get_child()})[: self.k]


class LangChainRAGPipeline:
    """把 LangChain 的加载、切分、向量库、retriever 和 chain 串起来。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings = DashScopeEmbeddings(settings)
        self.chat_client = ChatClient(settings)

    @property
    def index_dir(self) -> Path:
        return self.settings.vector_store_dir / "faiss_index"

    @property
    def index_manifest_path(self) -> Path:
        return self.index_dir / "index_manifest.json"

    def build_documents(self) -> list[Document]:
        documents = load_documents(self.settings.documents_dir)

        if not documents:
            raise ValueError(f"知识库目录中没有可读取文档：{self.settings.documents_dir}")

        return split_documents(
            documents=documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def index_documents(self) -> int:
        """建立 FAISS 向量索引并保存到本地。"""

        chunks = self.build_documents()
        vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(self.index_dir))
        self._write_index_manifest(chunks)
        return len(chunks)

    def load_vector_store(self) -> FAISS:
        """从本地加载 FAISS 向量索引。"""

        if not self.index_dir.exists():
            raise FileNotFoundError("向量索引不存在，请先运行 scripts/01_index_documents.py。")

        mismatches = self.validate_index_compatible()

        if mismatches:
            raise ValueError("向量索引配置和当前配置不一致，请重建索引：" + "；".join(mismatches))

        return FAISS.load_local(
            str(self.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def read_index_manifest(self) -> dict[str, Any] | None:
        """读取索引清单；旧索引可能没有这个文件。"""

        if not self.index_manifest_path.exists():
            return None

        return json.loads(self.index_manifest_path.read_text(encoding="utf-8"))

    def get_index_status(self) -> dict[str, Any]:
        """返回当前索引是否存在，以及是否和当前配置匹配。"""

        manifest = self.read_index_manifest()
        mismatches = self.validate_index_compatible()
        index_exists = self.index_dir.exists()

        return {
            "index_exists": index_exists,
            "index_dir": str(self.index_dir),
            "manifest_exists": manifest is not None,
            "is_compatible": index_exists and manifest is not None and not mismatches,
            "mismatches": mismatches,
            "current_config": self._index_config(),
            "manifest": manifest,
        }

    def validate_index_compatible(self) -> list[str]:
        """检查本地索引是否由当前 embedding 和切片参数生成。"""

        manifest = self.read_index_manifest()

        if manifest is None:
            return []

        mismatches: list[str] = []
        current_config = self._index_config()

        for key, current_value in current_config.items():
            manifest_value = manifest.get(key)

            if manifest_value != current_value:
                mismatches.append(f"{key}: 索引={manifest_value!r}, 当前={current_value!r}")

        return mismatches

    def _index_config(self) -> dict[str, Any]:
        return {
            "embedding_model": self.settings.embedding_model,
            "embedding_dimensions": self.settings.embedding_dimensions,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }

    def _write_index_manifest(self, chunks: list[Document]) -> None:
        document_files = sorted(
            {
                str(chunk.metadata.get("source_file", "unknown"))
                for chunk in chunks
            }
        )
        manifest = {
            **self._index_config(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": len(chunks),
            "document_count": len(document_files),
            "document_files": document_files,
        }
        self.index_manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def build_bm25_retriever(self, chunks: list[Document], k: int) -> BM25Retriever:
        """用 LangChain BM25Retriever 构建关键词检索器。"""

        retriever = BM25Retriever.from_documents(
            chunks,
            preprocess_func=tokenize_for_bm25,
        )
        retriever.k = k
        return retriever

    def build_retriever(self, k: int | None = None) -> BaseRetriever:
        """根据配置构建 vector、BM25 或 hybrid retriever。"""

        top_k = k or self.settings.top_k

        if self.settings.retrieval_mode == "vector":
            vector_store = self.load_vector_store()
            return vector_store.as_retriever(search_kwargs={"k": top_k})

        chunks = self.build_documents()

        if self.settings.retrieval_mode == "bm25":
            return self.build_bm25_retriever(chunks=chunks, k=top_k)

        candidate_k = max(self.settings.retrieval_candidate_k, top_k)
        vector_store = self.load_vector_store()
        vector_retriever = vector_store.as_retriever(search_kwargs={"k": candidate_k})
        bm25_retriever = self.build_bm25_retriever(chunks=chunks, k=candidate_k)

        ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[
                self.settings.rrf_vector_weight,
                self.settings.rrf_bm25_weight,
            ],
            c=self.settings.rrf_k,
        )
        return TopKRetriever(retriever=ensemble_retriever, k=top_k)

    def retrieve(self, question: str) -> list[Document]:
        retriever = self.build_retriever(k=self.settings.top_k)
        return retriever.invoke(question)

    def answer(self, question: str) -> tuple[str, list[Document]]:
        """检索资料并调用 LangChain LCEL chain 生成回答。"""

        retriever = self.build_retriever(k=self.settings.top_k)
        prompt = PromptTemplate.from_template(self.settings.prompt_path.read_text(encoding="utf-8"))

        chain = (
            {
                "context": retriever | RunnableLambda(format_documents),
                "question": RunnablePassthrough(),
            }
            | prompt
            | RunnableLambda(lambda value: self.chat_client.chat(value.to_string()))
        )

        answer = chain.invoke(question)
        citations = retriever.invoke(question)
        return answer, citations
