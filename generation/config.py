"""Settings for re-ranking, generation, memory, guardrails and evaluation.

Every value is an environment variable (or a line in the repository's .env, which is never committed),
so each choice below is a switch that needs no code change.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

ENV_FILE = Path(os.environ.get("CODESENSE_ENV_FILE", Path(__file__).resolve().parents[1] / ".env"))


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _get(name: str, default: str) -> str:
    value = os.environ.get(name, "")
    return value.strip() if value.strip() else default


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "")
    return default if not value.strip() else value.strip().lower() in {"1", "true", "yes", "on"}


def _opt_float(name: str) -> Optional[float]:
    value = os.environ.get(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    # LLM: ollama (local, native API so num_ctx can be set) | openai_compatible (NVIDIA NIM, vLLM, Groq) | mock
    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    gen_model: str
    vision_model: str
    judge_provider: str
    judge_base_url: str
    judge_api_key: str
    judge_model: str
    llm_timeout_s: float
    llm_max_retries: int
    ollama_num_ctx: int
    temperature: float
    max_tokens: int

    # re-ranking and context
    reranker: str            # none | cross_encoder | llm_reranker
    reranker_model: str
    rerank_top_n: int        # candidates scored by the reranker
    context_k: int           # evidence blocks given to the generator
    max_per_file: int
    feature_weight: float    # weight of code features (symbol / path / modality match) next to the reranker
    expand_evidence: bool    # second lookup from identifiers found in top log / doc / image evidence
    evidence_gate: Optional[float]  # abstain without an LLM call if the best rerank score is below this
    max_chunk_chars: int
    max_evidence_chars: int

    # guardrails
    injection_policy: str    # annotate | drop
    grounding_policy: str    # annotate | abstain | off
    max_question_chars: int

    # memory
    database_url: str
    qdrant_url: str
    memory_collection: str
    memory_window: int

    def public(self) -> dict:
        d = asdict(self)
        for k in ("llm_api_key", "judge_api_key"):
            d[k] = "***" if d[k] else ""
        d["database_url"] = d["database_url"].split("@")[-1]
        return d


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_env_file(ENV_FILE)
    provider = _get("CODESENSE_LLM_PROVIDER", "ollama")
    base = _get("CODESENSE_LLM_BASE_URL", "http://localhost:11434")
    key = os.environ.get("CODESENSE_LLM_API_KEY", "")
    return Settings(
        llm_provider=provider, llm_base_url=base, llm_api_key=key,
        gen_model=_get("CODESENSE_GEN_MODEL", "qwen3.8:27b"),
        vision_model=_get("CODESENSE_VISION_MODEL", "qwen3.8:27b"),
        judge_provider=_get("CODESENSE_JUDGE_PROVIDER", "ollama"),
        judge_base_url=_get("CODESENSE_JUDGE_BASE_URL", "http://localhost:11434"),
        judge_api_key=os.environ.get("CODESENSE_JUDGE_API_KEY", ""),
        judge_model=_get("CODESENSE_JUDGE_MODEL", "nemotron-3.5-lightning:30b"),
        llm_timeout_s=float(_get("CODESENSE_LLM_TIMEOUT_S", "180")),
        llm_max_retries=int(_get("CODESENSE_LLM_MAX_RETRIES", "2")),
        ollama_num_ctx=int(_get("CODESENSE_OLLAMA_NUM_CTX", "16384")),
        temperature=float(_get("CODESENSE_TEMPERATURE", "0.1")),
        max_tokens=int(_get("CODESENSE_MAX_TOKENS", "2500")),
        reranker=_get("CODESENSE_RERANKER", "llm_reranker"),
        reranker_model=_get("CODESENSE_RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B"),
        rerank_top_n=int(_get("CODESENSE_RERANK_TOP_N", "40")),
        context_k=int(_get("CODESENSE_CONTEXT_K", "8")),
        max_per_file=int(_get("CODESENSE_MAX_PER_FILE", "4")),
        feature_weight=float(_get("CODESENSE_FEATURE_WEIGHT", "0.3")),
        expand_evidence=_flag("CODESENSE_EXPAND_EVIDENCE", True),
        evidence_gate=_opt_float("CODESENSE_EVIDENCE_GATE"),
        max_chunk_chars=int(_get("CODESENSE_MAX_CHUNK_CHARS", "3500")),
        max_evidence_chars=int(_get("CODESENSE_MAX_EVIDENCE_CHARS", "24000")),
        injection_policy=_get("CODESENSE_INJECTION_POLICY", "annotate"),
        grounding_policy=_get("CODESENSE_GROUNDING_POLICY", "annotate"),
        max_question_chars=int(_get("CODESENSE_MAX_QUESTION_CHARS", "4000")),
        database_url=_get("CODESENSE_DATABASE_URL", "sqlite:///codesense_memory.db"),
        qdrant_url=_get("CODESENSE_QDRANT_URL", ""),
        memory_collection=_get("CODESENSE_MEMORY_COLLECTION", "codesense_memory"),
        memory_window=int(_get("CODESENSE_MEMORY_WINDOW", "4")),
    )
