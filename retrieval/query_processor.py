"""Adaptive Query Routing, Rewriting, and Decomposition.

Routing philosophy (saves latency & LLM tokens on simple queries):
  1. DIRECT             -> Easy, standalone lookup. Skip rewrite & decomposition;
                           go straight to hybrid retrieval.
  2. CONTEXTUAL         -> Follow-up referencing prior turns. Rewrite with chat
                           memory, skip decomposition.
  3. AGENTIC_MULTI_STEP -> Complex, multi-hop, dependency-trace, or cross-modal
                           question. Rewrite (if follow-up) + decompose into
                           targeted sub-queries with modality & graph flags.
"""

from __future__ import annotations

import json
import re
from typing import Callable, List, Optional, Tuple

from .models import ChatTurn, Modality, RouteDecision, RouteType, SubQuery

LLMCallable = Callable[[str, str], str]

# Pronouns / anaphora indicating a follow-up question referencing chat history
_FOLLOWUP_PATTERNS = re.compile(
    r"\b(it|its|that|this|these|those|them|there|same|above|previous|earlier|former|latter)\b"
    r"|^(and|also|what about|how about|why does it|where is it|can you show|explain more)\b",
    re.IGNORECASE,
)

# Multi-hop / analytical / engineering investigation keywords
_COMPLEX_PATTERNS = re.compile(
    r"\b("
    r"compare|versus|vs\.?|consistency|consistent|mismatch|differ(?:ence)?|"
    r"trace|end[- ]to[- ]end|flow|lifecycle|pipeline|architecture|"
    r"impact|affected|depend(?:s|encies|ency)?|callers?|callees?|upstream|downstream|"
    r"root[- ]?cause|investigate|debug|why (?:is|did|does) .* fail|"
    r"security|vulnerabilit(?:y|ies)|injection|unsafe|audit|"
    r"cross[- ]?file|across (?:files|modules|services)"
    r")\b",
    re.IGNORECASE,
)

# Graph-heavy queries (dependencies, callers, imports, architecture mapping)
_GRAPH_PATTERNS = re.compile(
    r"\b("
    r"depend(?:s|encies|ency)?|import(?:s|ed)?|caller(?:s)?|callee(?:s)?|"
    r"impact|affected|inherit(?:s|ance)?|subclass|flow|trace|architecture|diagram|"
    r"related (?:files|modules|tests)|where is .* (?:used|called|tested)"
    r")\b",
    re.IGNORECASE,
)

# Modality hint keywords
_MODALITY_KEYWORDS = {
    Modality.IMAGE.value: re.compile(
        r"\b(diagram|architecture diagram|workflow diagram|flowchart|screenshot|ui|image|visual|figure|er diagram|erd)\b",
        re.IGNORECASE,
    ),
    Modality.LOG.value: re.compile(
        r"\b(log|logs|traceback|stack ?trace|exception|error message|crash|failure output|stdout|stderr)\b",
        re.IGNORECASE,
    ),
    Modality.SCHEMA.value: re.compile(
        r"\b(schema|sql|database|table|column|foreign key|migration|erd|er diagram|entity[- ]relationship)\b",
        re.IGNORECASE,
    ),
    Modality.API_SPEC.value: re.compile(
        r"\b(openapi|swagger|api spec|endpoint spec|rest api|route|payload|status code)\b",
        re.IGNORECASE,
    ),
    Modality.TEST.value: re.compile(
        r"\b(test|tests|unit test|pytest|jest|test case|test report|coverage|assertion)\b",
        re.IGNORECASE,
    ),
    Modality.DOC.value: re.compile(
        r"\b(readme|doc|docs|documentation|guide|manual|config|configuration)\b",
        re.IGNORECASE,
    ),
    Modality.CODE.value: re.compile(
        r"\b(code|source|implementation|function|method|class|module|handler|controller|model|service|serializer|view)\b",
        re.IGNORECASE,
    ),
}

# Code symbols: CamelCase, snake_case, file paths, API paths, backticked tokens
_SYMBOL_PATTERN = re.compile(
    r"`([^`]+)`"
    r"|([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)"
    r"|(\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b)"
    r"|(\b[\w\-/]+\.(?:py|js|ts|tsx|jsx|java|go|php|sql|yaml|yml|json|md|log|png|jpg|svg|pdf)\b)"
    r"|(/[a-zA-Z0-9_\-/{}]+)"
)


def extract_code_symbols(query: str) -> List[str]:
    """Extract likely code identifiers, file paths, and API endpoints from a query."""
    symbols: List[str] = []
    for match in _SYMBOL_PATTERN.finditer(query):
        token = next((g for g in match.groups() if g), None)
        if token and token not in symbols:
            symbols.append(token)
    return symbols


def detect_modalities(query: str) -> List[str]:
    """Detect which modalities the user's query references."""
    found: List[str] = []
    for modality, pattern in _MODALITY_KEYWORDS.items():
        if pattern.search(query):
            found.append(modality)
    return found


class AdaptiveQueryRouter:
    """Fast, zero-LLM-latency router deciding DIRECT vs CONTEXTUAL vs AGENTIC_MULTI_STEP."""

    def route(
        self,
        query: str,
        chat_history: Optional[List[ChatTurn]] = None,
    ) -> RouteDecision:
        history = chat_history or []
        q = query.strip()
        symbols = extract_code_symbols(q)
        modalities = detect_modalities(q)
        needs_graph = bool(_GRAPH_PATTERNS.search(q))

        has_history = len(history) > 0
        has_followup_ref = has_history and (
            bool(_FOLLOWUP_PATTERNS.search(q)) or len(q.split()) <= 4
        )

        # Cross-modal: mentions a non-code visual/log/schema/spec modality alongside code/another modality
        non_code_modalities = [m for m in modalities if m != Modality.CODE.value]
        is_cross_modal = len(modalities) >= 2 and len(non_code_modalities) >= 1

        # Multi-part question (multiple '?' or explicit compound conjunctions)
        is_multi_part = q.count("?") >= 2 or bool(
            re.search(r"\b(and also|as well as|in addition to|then explain|and how does)\b", q, re.IGNORECASE)
        )
        is_complex = bool(_COMPLEX_PATTERNS.search(q))

        if is_cross_modal or is_complex or is_multi_part:
            reasons: List[str] = []
            if is_cross_modal:
                reasons.append(f"cross-modal ({', '.join(modalities)})")
            if is_complex:
                reasons.append("multi-hop/analytical intent")
            if is_multi_part:
                reasons.append("multi-part question")
            return RouteDecision(
                route=RouteType.AGENTIC_MULTI_STEP,
                reason="; ".join(reasons),
                detected_modalities=modalities,
                detected_symbols=symbols,
                needs_graph=needs_graph or is_cross_modal,
            )

        if has_followup_ref:
            return RouteDecision(
                route=RouteType.CONTEXTUAL,
                reason="follow-up query referencing prior chat context",
                detected_modalities=modalities,
                detected_symbols=symbols,
                needs_graph=needs_graph,
            )

        return RouteDecision(
            route=RouteType.DIRECT,
            reason="easy standalone query; skipping rewrite and decomposition",
            detected_modalities=modalities,
            detected_symbols=symbols,
            needs_graph=needs_graph,
        )


class QueryRewriter:
    """Rewrites follow-up queries into standalone queries using chat memory."""

    SYSTEM_PROMPT = (
        "You rewrite follow-up software engineering questions into self-contained, "
        "standalone search queries using the conversation history. "
        "Preserve exact file names, function/class names, and technical terms. "
        "Output ONLY the rewritten query text, nothing else."
    )

    def __init__(self, llm_fn: Optional[LLMCallable] = None) -> None:
        self.llm_fn = llm_fn

    def rewrite(
        self,
        query: str,
        chat_history: List[ChatTurn],
        session_summary: str = "",
    ) -> str:
        if not chat_history:
            return query

        if self.llm_fn is not None:
            history_lines: List[str] = []
            if session_summary:
                history_lines.append(f"Summary: {session_summary}")
            for turn in chat_history[-4:]:
                history_lines.append(f"User: {turn.user_query}")
                if turn.assistant_answer:
                    history_lines.append(f"Assistant: {turn.assistant_answer[:300]}")
            user_prompt = (
                "Conversation history:\n"
                + "\n".join(history_lines)
                + f"\n\nFollow-up question: {query}\nStandalone query:"
            )
            try:
                rewritten = self.llm_fn(self.SYSTEM_PROMPT, user_prompt).strip()
                if rewritten:
                    return rewritten
            except Exception:
                pass  # Fall back to deterministic rewrite

        # Deterministic offline fallback: carry over key symbols & files from last turn
        last_turn = chat_history[-1]
        context_terms: List[str] = []
        for sym in extract_code_symbols(last_turn.rewritten_query or last_turn.user_query):
            if sym not in query and sym not in context_terms:
                context_terms.append(sym)
        for cite in last_turn.citations[:2]:
            fp = cite.get("file_path")
            sym = cite.get("symbol_name")
            for item in (sym, fp):
                if item and item not in query and item not in context_terms:
                    context_terms.append(item)

        if context_terms:
            return f"{query} (context: {', '.join(context_terms[:4])})"
        return f"{query} (regarding: {last_turn.user_query})"


class QueryDecomposer:
    """Decomposes complex or cross-modal queries into targeted sub-queries."""

    SYSTEM_PROMPT = (
        "You decompose complex software repository questions into 2-4 focused retrieval sub-queries. "
        "Return a JSON array of objects: "
        '[{"text": "...", "target_modalities": ["code"|"doc"|"image"|"log"|"schema"|"api_spec"|"test"], "use_graph": true|false}]. '
        "Output ONLY valid JSON."
    )

    def __init__(self, llm_fn: Optional[LLMCallable] = None) -> None:
        self.llm_fn = llm_fn

    def decompose(self, query: str, decision: RouteDecision) -> List[SubQuery]:
        if self.llm_fn is not None:
            user_prompt = (
                f"Question: {query}\n"
                f"Detected modalities: {decision.detected_modalities}\n"
                f"Detected symbols: {decision.detected_symbols}\n"
                "Decompose into focused sub-queries:"
            )
            try:
                raw = self.llm_fn(self.SYSTEM_PROMPT, user_prompt).strip()
                # Strip markdown fences if present
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
                parsed = json.loads(raw)
                if isinstance(parsed, list) and parsed:
                    sub_queries = [
                        SubQuery(
                            text=str(item["text"]),
                            target_modalities=list(item.get("target_modalities", [])),
                            use_graph=bool(item.get("use_graph", decision.needs_graph)),
                            reason="llm_decomposition",
                        )
                        for item in parsed
                        if isinstance(item, dict) and item.get("text")
                    ]
                    if sub_queries:
                        return sub_queries[:4]
            except Exception:
                pass  # Fall back to deterministic decomposition

        # Deterministic rule-based decomposition
        sub_queries: List[SubQuery] = []
        modalities = decision.detected_modalities

        # 1. If cross-modal, create a dedicated sub-query per modality
        if len(modalities) >= 2:
            for mod in modalities[:3]:
                sub_queries.append(
                    SubQuery(
                        text=f"{query} [{mod}]",
                        target_modalities=[mod],
                        use_graph=(mod == Modality.CODE.value and decision.needs_graph),
                        reason=f"cross_modal_split:{mod}",
                    )
                )
            return sub_queries

        # 2. Split multi-part questions on '?' or 'and also'
        clauses = [
            c.strip()
            for c in re.split(r"\?\s+|\band also\b|\bas well as\b", query, flags=re.IGNORECASE)
            if len(c.strip()) > 6
        ]
        if len(clauses) >= 2:
            for clause in clauses[:3]:
                sub_queries.append(
                    SubQuery(
                        text=clause,
                        target_modalities=detect_modalities(clause) or modalities,
                        use_graph=bool(_GRAPH_PATTERNS.search(clause)) or decision.needs_graph,
                        reason="clause_split",
                    )
                )
            return sub_queries

        # 3. Single complex/analytical query: pair semantic lookup with dependency/graph lookup
        sub_queries.append(
            SubQuery(
                text=query,
                target_modalities=modalities,
                use_graph=decision.needs_graph,
                reason="primary_complex_query",
            )
        )
        if decision.needs_graph or decision.detected_symbols:
            sym_hint = " ".join(decision.detected_symbols) if decision.detected_symbols else query
            sub_queries.append(
                SubQuery(
                    text=f"dependencies callers related modules for {sym_hint}",
                    target_modalities=[Modality.CODE.value, Modality.TEST.value],
                    use_graph=True,
                    reason="graph_dependency_expansion",
                )
            )
        return sub_queries


class QueryProcessor:
    """Facade combining AdaptiveQueryRouter, QueryRewriter, and QueryDecomposer."""

    def __init__(self, llm_fn: Optional[LLMCallable] = None) -> None:
        self.router = AdaptiveQueryRouter()
        self.rewriter = QueryRewriter(llm_fn=llm_fn)
        self.decomposer = QueryDecomposer(llm_fn=llm_fn)

    def process(
        self,
        query: str,
        chat_history: Optional[List[ChatTurn]] = None,
        session_summary: str = "",
    ) -> Tuple[RouteDecision, str, List[SubQuery], bool, bool]:
        """Returns (decision, rewritten_query, sub_queries, was_rewritten, was_decomposed)."""
        history = chat_history or []
        decision = self.router.route(query, history)

        if decision.route == RouteType.DIRECT:
            sub_queries = [
                SubQuery(
                    text=query,
                    target_modalities=decision.detected_modalities,
                    use_graph=decision.needs_graph,
                    reason="direct_retrieval",
                )
            ]
            return decision, query, sub_queries, False, False

        if decision.route == RouteType.CONTEXTUAL:
            rewritten = self.rewriter.rewrite(query, history, session_summary)
            # Re-check symbols/modalities after rewriting
            updated_modalities = detect_modalities(rewritten) or decision.detected_modalities
            sub_queries = [
                SubQuery(
                    text=rewritten,
                    target_modalities=updated_modalities,
                    use_graph=decision.needs_graph or bool(_GRAPH_PATTERNS.search(rewritten)),
                    reason="contextual_rewrite",
                )
            ]
            return decision, rewritten, sub_queries, True, False

        # AGENTIC_MULTI_STEP
        was_rewritten = False
        effective_query = query
        if history and _FOLLOWUP_PATTERNS.search(query):
            effective_query = self.rewriter.rewrite(query, history, session_summary)
            was_rewritten = True

        sub_queries = self.decomposer.decompose(effective_query, decision)
        return decision, effective_query, sub_queries, was_rewritten, True
