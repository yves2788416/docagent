"""模型调用：只有 ``chat()`` 一个方法。

- ``ollama``：本机模型（默认，数据不出内网，这是能卖给客户的前提）
- ``openai``：任何 OpenAI 兼容接口，客户有云端配额时用
- ``ScriptedLLM``：测试用，按剧本回话

评测台必须在没有模型的环境里跑得起来，否则 CI 就成了摆设 —— 这是接口化的原因。
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

import requests


class LLMError(RuntimeError):
    """模型调用失败。"""


class LLM:
    name = "base"

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        raise NotImplementedError


class OllamaLLM(LLM):
    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.0),
                "num_predict": kwargs.get("max_tokens", 1024),
            },
        }
        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Ollama 调用失败（{self.base_url}，model={self.model}）：{exc}") from exc

        data = resp.json()
        content = (data.get("message") or {}).get("content")
        if content is None:
            raise LLMError("Ollama 返回格式异常：" + json.dumps(data, ensure_ascii=False)[:200])
        return content


class OpenAICompatibleLLM(LLM):
    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        if not self.api_key:
            raise LLMError(f"provider=openai 需要 api_key（当前 base_url={self.base_url}）")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.0),
            "max_tokens": kwargs.get("max_tokens", 1024),
            "stream": False,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"接口调用失败（{self.base_url}）：{exc}") from exc

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("接口返回格式异常：" + json.dumps(data, ensure_ascii=False)[:200]) from exc


class ScriptedLLM(LLM):
    """测试用：按顺序返回预设内容，并记录收到的 prompt。"""

    name = "scripted"

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[List[Dict[str, str]]] = []

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        self.calls.append(messages)
        if not self._responses:
            raise LLMError("ScriptedLLM 的预设回复用完了")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Callable):
            return item(messages)
        return item


def build_llm(spec: Optional[Dict[str, Any]]) -> LLM:
    spec = spec or {}
    provider = (spec.get("provider") or "ollama").lower()

    if provider == "ollama":
        return OllamaLLM(
            model=spec.get("model") or "qwen2.5:7b",
            base_url=spec.get("base_url") or "http://127.0.0.1:11434",
        )
    if provider in ("openai", "deepseek"):
        return OpenAICompatibleLLM(
            model=spec.get("model") or "deepseek-chat",
            base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
            api_key=spec.get("api_key") or os.environ.get("DEEPSEEK_API_KEY", ""),
        )
    raise LLMError(f"不支持的 provider：{provider}")