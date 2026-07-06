"""聊天模型客户端。

为了聚焦 LangChain RAG 主流程，这里用一个轻量 HTTP 客户端调用
OpenAI-compatible Chat Completions 接口，然后在 chain 里用 RunnableLambda 包装。
"""

from __future__ import annotations

from typing import Any

import httpx

from app.config import Settings


class ChatClient:
    """OpenAI-compatible 聊天模型客户端。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def chat(self, prompt: str, temperature: float = 0.2, max_tokens: int = 800) -> str:
        if not self.settings.llm_api_key:
            raise ValueError("缺少 LLM_API_KEY。")

        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.chat_model,
            "messages": [
                {"role": "system", "content": "你是一个严谨的企业知识库问答助手。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        try:
            with httpx.Client(timeout=60) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"聊天模型请求失败：status={error.response.status_code}, body={error.response.text}"
            ) from error
        except httpx.RequestError as error:
            raise RuntimeError(f"聊天模型网络请求失败：{error}") from error

        return self._extract_content(response.json())

    def _extract_content(self, data: dict[str, Any]) -> str:
        choices = data.get("choices")

        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"聊天模型响应缺少 choices：{data}")

        message = choices[0].get("message") if isinstance(choices[0], dict) else None

        if not isinstance(message, dict):
            raise RuntimeError(f"聊天模型响应缺少 message：{data}")

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"聊天模型响应缺少有效 content：{data}")

        return content.strip()
