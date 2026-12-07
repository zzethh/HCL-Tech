"""Re-ranking and context building: retrieval candidates in, the evidence the generator sees out.

    builder = ContextBuilder(search=retriever)                 # search: anything with .lookup(text, k)
    ctx = builder.build(question, candidates, route)           # candidates: team standard chunk dicts
    ctx.evidence, ctx.best_score

Steps (each switchable through Settings / env; defaults chosen by evaluation/compare_rerankers.py):
  1. evidence expansion: identifiers found in the top log / doc / image / test candidates (UPPER_SNAKE settings,
     CamelCase classes, dotted names, file paths) drive one extra lookup, so a log that says "UrlsMixin" pulls in
     UrlsMixin.py even though the question never named it
  2. re-ranker score in [0, 1]: cross-encoder (bge-reranker-v2-m3) or LLM re-ranker (Qwen3-Reranker-4B)
  3. code features: symbol / path / identifier / modality match with the question, weighted next to the score
  4. selection: dedupe overlapping line ranges, at most N chunks per file, and keep at least one chunk of a
     modality the question asks for (diagram, log, test) when one was retrieved
  5. evidence gate input: best re-ranker score (the pipeline abstains below CODESENSE_EVIDENCE_GATE)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..observability.tracing import STAGE_LATENCY, get_tracer
from .config import Settings, get_settings

IDENT = re.compile(r"\b([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z_][a-z0-9_]*\.[a-z_][\w.]*|[\w/.-]+\.py)\b")
QUESTION_IDENT = re.compile(r"`([^`]+)`|\b([A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+|[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[\w/.-]+\.(?:py|md|log|xml|png))\b")
GENERIC = {"django.urls", "self.request", "settings.py", "models.py", "api.py", "urls.py", "README.md"}
NON_CODE = {"log", "doc", "image", "config"}
MODALITY_KIND = {"image": {"image"}, "log": {"log"}}

_MODELS: Dict[str, Any] = {}


def _device() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return f"cuda:{free.index(max(free))}"


def rerank_text(c: Dict[str, Any], limit: int = 1800) -> str:
    head = c["path"] + (f" :: {c['symbol']}" if c.get("symbol") else "")
    return f"{head}\n{c['text'][:limit]}"


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3") -> None:
        if model not in _MODELS:
            from sentence_transformers import CrossEncoder

            ce = CrossEncoder(model, device=_device(), max_length=1024)
            ce.model.half()
            _MODELS[model] = ce
        self.model = _MODELS[model]

    def score(self, question: str, chunks: List[Dict[str, Any]]) -> List[float]:
        import torch

        if not chunks:
            return []
        logits = self.model.predict([(question, rerank_text(c)) for c in chunks], batch_size=16,
                                    show_progress_bar=False, convert_to_tensor=True)
        return torch.sigmoid(logits.float()).tolist()


class LLMReranker:
    """Qwen3-Reranker: P("yes") that the document helps answer the query, from the next-token logits."""

    INSTRUCT = ("Given a question about a software repository, judge whether this code, documentation, log, "
                "test report or diagram description is useful evidence for answering it")
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
              "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, model: str = "Qwen/Qwen3-Reranker-4B") -> None:
        if model not in _MODELS:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model, padding_side="left")
            lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16).to(_device()).eval()
            _MODELS[model] = (tok, lm)
        self.tok, self.lm = _MODELS[model]
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.SUFFIX, add_special_tokens=False)

    def score(self, question: str, chunks: List[Dict[str, Any]], batch: int = 4) -> List[float]:
        import torch

        out: List[float] = []
        for i in range(0, len(chunks), batch):
            texts = [f"<Instruct>: {self.INSTRUCT}\n<Query>: {question}\n<Document>: {rerank_text(c, 1500)}" for c in chunks[i:i + batch]]
            enc = self.tok(texts, padding=False, truncation=True, max_length=1024, add_special_tokens=False,
                           return_attention_mask=False)  # masks are rebuilt by pad() after adding the template
            enc["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
            enc = self.tok.pad(enc, padding=True, return_tensors="pt").to(self.lm.device)
            with torch.no_grad():
                logits = self.lm(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out += torch.softmax(pair, dim=1)[:, 1].tolist()
        return out


def question_identifiers(question: str, extra: Optional[List[str]] = None) -> List[str]:
    found = [next(g for g in m.groups() if g) for m in QUESTION_IDENT.finditer(question)]
    return list(dict.fromkeys([f.strip() for f in found + list(extra or []) if len(f.strip()) > 2]))


def artefact_identifiers(chunks: List[Dict[str, Any]], limit: int = 12) -> List[str]:
    """Identifiers named by top log / doc / image / test chunks: the second hop of a multi-hop question."""
    counts: Dict[str, int] = {}
    for c in chunks:
        text = c["text"] + " " + " ".join(c.get("entities") or [])
        for m in IDENT.finditer(text):
            name = m.group(1).strip(".")
            if name not in GENERIC and len(name) > 4 and not name.startswith(("http", "www")):
                counts[name] = counts.get(name, 0) + 1

    def priority(name: str) -> int:  # settings and class names say more than logger names like django.request
        if re.fullmatch(r"[A-Z][A-Z0-9_]+", name):
            return 0
        if re.fullmatch(r"[A-Z][A-Za-z0-9]+", name):
            return 1
        return 2 if name.endswith(".py") else 3

    return sorted(counts, key=lambda n: (priority(n), -counts[n]))[:limit]


def features(c: Dict[str, Any], idents: List[str], wanted_kinds: set) -> float:
    """Mean of four 0/1 signals the router or the question already gives us."""
    low_text = c["text"].lower()
    sym = (c.get("symbol") or "").lower()
    base = c["path"].rsplit("/", 1)[-1].lower()
    lows = [i.lower().strip("`") for i in idents]
    symbol_hit = any(i == sym or (sym and i == sym.rsplit(".", 1)[-1]) for i in lows)
    path_hit = any(i == base or i.endswith("/" + base) or i in c["path"].lower() for i in lows if "." in i or "/" in i)
    ident_hit = bool(lows) and sum(i in low_text for i in lows) / len(lows) >= 0.5
    modality_hit = c["kind"] in wanted_kinds
    return (symbol_hit + path_hit + ident_hit + modality_hit) / 4


@dataclass
class Context:
    evidence: List[Dict[str, Any]]
    best_score: Optional[float]
    expansion_terms: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)


class ContextBuilder:
    def __init__(self, settings: Optional[Settings] = None, search: Any = None, reranker: Any = "settings",
                 use_features: Optional[bool] = None, expand: Optional[bool] = None, select: bool = True) -> None:
        self.s = settings or get_settings()
        self.search = search
        if reranker == "settings":
            reranker = {"cross_encoder": lambda: CrossEncoderReranker(self.s.reranker_model),
                        "llm_reranker": lambda: LLMReranker(self.s.reranker_model if "Qwen" in self.s.reranker_model else "Qwen/Qwen3-Reranker-4B"),
                        "none": lambda: None}[self.s.reranker]()
        self.reranker = reranker
        self.use_features = self.s.feature_weight > 0 if use_features is None else use_features
        self.expand = self.s.expand_evidence if expand is None else expand
        self.select = select

    def build(self, question: str, candidates: List[Dict[str, Any]], route: Optional[Dict[str, Any]] = None,
              memory_terms: Optional[List[str]] = None) -> Context:
        tracer = get_tracer()
        route = route or {}
        timings: Dict[str, float] = {}
        wanted = set().union(*(MODALITY_KIND.get(m, set()) for m in route.get("detected_modalities", [])))
        idents = question_identifiers(question, list(route.get("detected_symbols", [])) + list(memory_terms or []))
        pool = [dict(c) for c in candidates[: self.s.rerank_top_n]]

        with tracer.span("context.expand", enabled=self.expand) as span:
            t0 = time.perf_counter()
            terms: List[str] = []
            if self.expand and self.search is not None:
                files = {c["path"] for c in pool[:10] if c["kind"] in NON_CODE or "/test" in c["path"]}
                artefacts = [c for c in pool if c["path"] in files]
                terms = artefact_identifiers(artefacts) + list(memory_terms or [])
                if terms:
                    seen = {c["id"] for c in pool}
                    for hit in self.search.lookup(" ".join(terms), k=12):
                        if hit["id"] not in seen:
                            pool.append({**hit, "retrieval": {"found_by": ["expansion"]}})
                            seen.add(hit["id"])
            span.set_attributes(terms=terms, pool=len(pool))
            timings["expand_ms"] = (time.perf_counter() - t0) * 1000

        with tracer.span("context.rerank", reranker=type(self.reranker).__name__ if self.reranker else "none") as span:
            t0 = time.perf_counter()
            if self.reranker is not None:
                scores = self.reranker.score(question, pool)
            else:  # RRF order turned into a descending score
                scores = [1.0 / (1 + i) for i in range(len(pool))]
            for c, sc in zip(pool, scores):
                c["rerank_score"] = round(float(sc), 4)
                c["feature_score"] = round(features(c, idents, wanted), 3) if self.use_features else 0.0
                c["final_score"] = round(c["rerank_score"] + self.s.feature_weight * c["feature_score"], 4)
            pool.sort(key=lambda c: -c["final_score"])
            timings["rerank_ms"] = (time.perf_counter() - t0) * 1000
            span.set_attributes(top=[f"{c['path']}:{c['start_line']} {c['final_score']}" for c in pool[:5]])
        STAGE_LATENCY.observe(timings["rerank_ms"] / 1000, stage="rerank")

        chosen = self._select(pool, wanted) if self.select else pool[: self.s.context_k]
        best = max((c["rerank_score"] for c in pool), default=None) if self.reranker is not None else None
        return Context(evidence=chosen, best_score=best, expansion_terms=terms, timings=timings)

    def _select(self, pool: List[Dict[str, Any]], wanted: set) -> List[Dict[str, Any]]:
        k, per_file = self.s.context_k, self.s.max_per_file
        chosen: List[Dict[str, Any]] = []
        files: Dict[str, int] = {}

        def overlaps(c):
            return any(o["path"] == c["path"] and c["start_line"] and o["start_line"]
                       and c["start_line"] <= o["end_line"] and o["start_line"] <= c["end_line"] for o in chosen)

        for c in pool:
            if len(chosen) >= k:
                break
            cap = 2 if c["kind"] in NON_CODE else per_file
            if files.get(c["path"], 0) >= cap or overlaps(c):
                continue
            chosen.append(c)
            files[c["path"]] = files.get(c["path"], 0) + 1
        for kind in wanted:  # make sure a requested modality is present if it was retrieved at all
            if not any(c["kind"] == kind for c in chosen):
                extra = next((c for c in pool if c["kind"] == kind and c not in chosen), None)
                if extra is None:
                    continue
                if len(chosen) >= k:
                    chosen[-1] = extra
                else:
                    chosen.append(extra)
        return chosen
