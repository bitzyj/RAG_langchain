"""LangChain Embeddings 实现。

包含两个实现：
- 教学版 hash embedding：不调用外部 API。
- DashScope embedding：调用阿里云百炼 text embedding 原生接口。
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re

import httpx
from langchain_core.embeddings import Embeddings

from app.config import Settings


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+")
TEACHING_MODELS = {"", "demo-hash-embedding", "hash-embedding", "teaching-embedding"}


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector))

    if length == 0:
        return vector

    return [value / length for value in vector]


def _teaching_embedding(text: str, dimensions: int = 512) -> list[float]:
    vector = [0.0 for _ in range(dimensions)]
    counts = Counter(_tokenize(text))

    for token, count in counts.items():
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % dimensions
        vector[bucket] += float(count)

    return _normalize(vector)


class DashScopeEmbeddings(Embeddings):
    """适配 LangChain 的 DashScope Embeddings。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """把知识库 chunks 转成向量。"""

        if self.settings.embedding_model in TEACHING_MODELS:
            return [_teaching_embedding(text) for text in texts]

        return self._embed_with_dashscope(texts=texts, text_type="document")

    def embed_query(self, text: str) -> list[float]:
        """把用户问题转成查询向量。"""

        if self.settings.embedding_model in TEACHING_MODELS:
            return _teaching_embedding(text)

        return self._embed_with_dashscope(texts=[text], text_type="query")[0]

    def _embed_with_dashscope(self, texts: list[str], text_type: str) -> list[list[float]]:
        if not texts:
            return []

        if not self.settings.embedding_api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY 或 EMBEDDING_API_KEY。")

        if text_type not in {"document", "query"}:
            raise ValueError('text_type 只能是 "document" 或 "query"。')

        if self.settings.embedding_batch_size <= 0:
            raise ValueError("EMBEDDING_BATCH_SIZE 必须大于 0。")

        all_vectors: list[list[float]] = []

        with httpx.Client(timeout=60) as client:
            for start in range(0, len(texts), self.settings.embedding_batch_size):
                batch = texts[start : start + self.settings.embedding_batch_size]
                all_vectors.extend(
                    self._request_dashscope_batch(
                        client=client,
                        texts=batch,
                        text_type=text_type,
                    )
                )

        if len(all_vectors) != len(texts):
            raise RuntimeError(f"embedding 返回数量不匹配：输入 {len(texts)}，返回 {len(all_vectors)}。")

        self._validate_vectors(all_vectors)
        return all_vectors

    def _request_dashscope_batch(
        self,
        client: httpx.Client,
        texts: list[str],
        text_type: str,
    ) -> list[list[float]]:
        safe_texts = [text if text.strip() else " " for text in texts]
        payload = {
            "model": self.settings.embedding_model,
            "input": {"texts": safe_texts},
            "parameters": {"text_type": text_type},
        }

        if self.settings.embedding_dimensions is not None:
            payload["parameters"]["dimension"] = self.settings.embedding_dimensions

        headers = {
            "Authorization": f"Bearer {self.settings.embedding_api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = client.post(self.settings.embedding_base_url, headers=headers, json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"DashScope embedding API 请求失败："
                f"status={error.response.status_code}, body={error.response.text}"
            ) from error
        except httpx.RequestError as error:
            raise RuntimeError(f"DashScope embedding API 网络请求失败：{error}") from error

        vectors = self._extract_vectors(response.json())

        if len(vectors) != len(texts):
            raise RuntimeError(f"当前批次 embedding 返回数量不匹配：输入 {len(texts)}，返回 {len(vectors)}。")

        self._validate_vectors(vectors)
        return vectors

    def _extract_vectors(self, data: dict) -> list[list[float]]:
        output = data.get("output")

        if not isinstance(output, dict):
            raise RuntimeError(f"DashScope 响应中缺少 output：{data}")

        embeddings = output.get("embeddings")

        if not isinstance(embeddings, list):
            raise RuntimeError(f"DashScope 响应中缺少 output.embeddings：{data}")

        sorted_items = sorted(
            embeddings,
            key=lambda item: item.get("text_index", 0) if isinstance(item, dict) else 0,
        )
        vectors: list[list[float]] = []

        for item in sorted_items:
            if not isinstance(item, dict) or "embedding" not in item:
                raise RuntimeError(f"DashScope 响应中存在无效 embedding 项：{data}")

            vectors.append(item["embedding"])

        return vectors

    def _validate_vectors(self, vectors: list[list[float]]) -> None:
        if not vectors:
            return

        first_dimension = len(vectors[0])

        for index, vector in enumerate(vectors):
            if len(vector) != first_dimension:
                raise RuntimeError(f"第 {index} 个向量维度不一致。")
