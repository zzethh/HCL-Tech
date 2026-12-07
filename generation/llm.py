"""One chat client for every model backend, with tracing, metrics, retries and JSON mode.

Messages use one shape: {"role": "system"|"user"|"assistant", "content": str, "images": [data URIs]?}.

  ollama             native /api/chat (sets num_ctx; Ollama's OpenAI endpoint silently caps the context)
  openai_compatible  /v1/chat/completions: NVIDIA NIM free tier, vLLM, Groq, OpenRouter
  mock               scripted replies for offline checks
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import httpx

from ..observability.tracing import LLM_LATENCY, LLM_REQUESTS, LLM_TOKENS, TRACE_CONTENT, get_tracer
from .config import Settings, get_settings

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_RETRY = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: float = 0.0
    finish_reason: Optional[str] = None
    attempts: int = 1
    raw: Dict[str, Any] = field(default_factory=dict)


class LLMClient:
    provider = "base"

    def __init__(self, model: str, role: str, settings: Settings, base_url: str = "", api_key: str = "") -> None:
        self.model, self.role, self.settings = model, role, settings
        self.base_url = base_url.rstrip("/")
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
        self.http = httpx.Client(timeout=httpx.Timeout(settings.llm_timeout_s, connect=10.0), headers=headers)

    def chat(self, messages: List[Dict[str, Any]], *, json_mode: bool = False, temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> LLMResponse:
        temperature = self.settings.temperature if temperature is None else temperature
        max_tokens = max_tokens or self.settings.max_tokens
        with get_tracer().span("llm.chat", kind="client", **{
                "llm.provider": self.provider, "llm.model": self.model, "llm.role": self.role,
                "llm.json_mode": json_mode, "llm.n_images": sum(len(m.get("images") or []) for m in messages)}) as span:
            if TRACE_CONTENT:
                span.set_attribute("llm.prompt", "\n\n".join(f"<{m['role']}>\n{m.get('content', '')}" for m in messages))
            t0 = time.perf_counter()
            try:
                resp = self._call(messages, temperature, max_tokens, json_mode)
            except Exception:
                LLM_REQUESTS.inc(model=self.model, role=self.role, status="error")
                raise
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            resp.content = _THINK.sub("", resp.content or "").strip()
            span.set_attributes(**{"llm.prompt_tokens": resp.prompt_tokens, "llm.completion_tokens": resp.completion_tokens,
                                   "llm.latency_ms": resp.latency_ms, "llm.finish_reason": resp.finish_reason,
                                   "llm.attempts": resp.attempts})
            if TRACE_CONTENT:
                span.set_attribute("llm.response", resp.content)
            LLM_REQUESTS.inc(model=self.model, role=self.role, status="ok")
            LLM_LATENCY.observe(resp.latency_ms / 1000, model=self.model, role=self.role)
            for kind, n in (("prompt", resp.prompt_tokens), ("completion", resp.completion_tokens)):
                if n:
                    LLM_TOKENS.inc(n, model=self.model, role=self.role, type=kind)
            return resp

    def _post(self, url: str, payload: dict) -> tuple[dict, int]:
        attempts, last = self.settings.llm_max_retries + 1, ""
        for attempt in range(1, attempts + 1):
            try:
                r = self.http.post(url, json=payload)
                if r.status_code < 400:
                    return r.json(), attempt
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in _RETRY:
                    raise LLMError(f"{url}: {last}")
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            if attempt < attempts:
                time.sleep(min(20.0, 2 ** (attempt - 1) + random.random()))
        raise LLMError(f"{url} failed after {attempts} attempts: {last}")

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


class OllamaClient(LLMClient):
    provider = "ollama"

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:
        native = [{"role": m["role"], "content": m.get("content", ""),
                   **({"images": [i.split(",", 1)[-1] for i in m["images"]]} if m.get("images") else {})} for m in messages]
        payload = {"model": self.model, "messages": native, "stream": False, "think": False,
                   "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": self.settings.ollama_num_ctx}}
        if json_mode:
            payload["format"] = "json"
        data, attempts = self._post(f"{self.base_url}/api/chat", payload)
        return LLMResponse(content=(data.get("message") or {}).get("content", ""), model=data.get("model", self.model),
                           prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
                           finish_reason=data.get("done_reason"), attempts=attempts)


class OpenAICompatibleClient(LLMClient):
    provider = "openai_compatible"

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:
        conv = []
        for m in messages:
            if m.get("images"):
                parts = [{"type": "text", "text": m.get("content", "")}] + [{"type": "image_url", "image_url": {"url": i}} for i in m["images"]]
                conv.append({"role": m["role"], "content": parts})
            else:
                conv.append({"role": m["role"], "content": m.get("content", "")})
        payload: Dict[str, Any] = {"model": self.model, "messages": conv, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        url = f"{self.base_url}/chat/completions" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/chat/completions"
        try:
            data, attempts = self._post(url, payload)
        except LLMError as exc:
            if not json_mode or "HTTP 400" not in str(exc):
                raise
            payload.pop("response_format")  # server without JSON mode
            data, attempts = self._post(url, payload)
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return LLMResponse(content=(choice.get("message") or {}).get("content") or "", model=data.get("model", self.model),
                           prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                           finish_reason=choice.get("finish_reason"), attempts=attempts)


class MockLLM(LLMClient):
    """Scripted replies: a list (consumed in order, last repeats) or a function of the messages."""

    provider = "mock"

    def __init__(self, script: Union[Sequence[str], Callable[[list], str]] = ('{"answer": "mock", "claims": []}',),
                 role: str = "generator", settings: Optional[Settings] = None) -> None:
        super().__init__("mock-model", role, settings or get_settings())
        self.script, self.calls = script, []

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:
        self.calls.append(messages)
        content = self.script(messages) if callable(self.script) else list(self.script)[min(len(self.calls), len(self.script)) - 1]
        return LLMResponse(content=content, model=self.model, prompt_tokens=sum(len(m.get("content", "")) for m in messages) // 4,
                           completion_tokens=len(content) // 4, finish_reason="stop")


def get_llm(role: str = "generator", settings: Optional[Settings] = None, model: Optional[str] = None) -> LLMClient:
    """role: generator | vision | judge."""
    s = settings or get_settings()
    if role == "judge":
        provider, base, key, default = s.judge_provider, s.judge_base_url, s.judge_api_key, s.judge_model
    else:
        provider, base, key = s.llm_provider, s.llm_base_url, s.llm_api_key
        default = s.vision_model if role == "vision" else s.gen_model
    if provider == "mock":
        return MockLLM(role=role, settings=s)
    cls = OpenAICompatibleClient if provider == "openai_compatible" else OllamaClient
    return cls(model or default, role, s, base, key)


def parse_json(text: str) -> Optional[Dict[str, Any]]:
    """First JSON object in a reply; tolerates fences, thinking tags and trailing text (e.g. a code block)."""
    if not text:
        return None
    text = _THINK.sub("", text).strip()
    for candidate in [text] + re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for m in list(re.finditer(r"\{", text))[:20]:
        try:
            value, _ = decoder.raw_decode(text, m.start())
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    return None
