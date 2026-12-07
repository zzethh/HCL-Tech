"""LLM-as-judge for answer quality and claim-level groundedness.

The judge is a different model from the generator (CODESENSE_JUDGE_MODEL), so no model grades its own
phrasing. Raw judge replies are stored with every result; a reply that does not parse gives an empty score,
never an estimated one.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..generation.llm import LLMClient, get_llm, parse_json
from ..observability.tracing import get_tracer

QUALITY = """You are grading an AI assistant's answer to a question about a software repository.

Question:
{question}

Reference answer (written by the evaluators):
{reference}

Assistant's answer:
{answer}

Score 1-5 each:
- correctness: facts agree with the reference (5 fully correct, 3 partly correct with a notable error or gap, 1 wrong)
- relevance: addresses the question (5 directly, 1 off-topic)
- completeness: covers the key points of the reference (5 all, 3 about half, 1 none)
If the reference says the repository lacks the information and the assistant declines, that is correct (5).
Ignore citation markers such as [E1]. Do not reward length.
Reply with JSON only: {{"correctness": n, "relevance": n, "completeness": n, "rationale": "one or two sentences"}}"""

GROUNDED = """Check whether an AI assistant's answer is supported by the repository evidence it was given.

Evidence:
{evidence}

Answer:
{answer}

Split the answer into its distinct factual claims about the repository (skip general programming knowledge).
Label each: "supported" (evidence states or shows it), "partial", or "unsupported".
Reply with JSON only: {{"claims": [{{"claim": "...", "verdict": "supported|partial|unsupported"}}]}}"""


class Judge:
    def __init__(self, llm: Optional[LLMClient] = None, max_evidence_chars: int = 14000) -> None:
        self.llm = llm or get_llm("judge")
        self.max_evidence_chars = max_evidence_chars

    def _ask(self, prompt: str):
        resp = self.llm.chat([{"role": "user", "content": prompt}], json_mode=True, temperature=0.0, max_tokens=1500)
        return parse_json(resp.content), resp.content

    def quality(self, question: str, reference: Optional[str], answer: str) -> Dict[str, Any]:
        if not reference:
            return {"rationale": "no reference answer"}
        with get_tracer().span("eval.judge.quality"):
            parsed, raw = self._ask(QUALITY.format(question=question, reference=reference, answer=answer[:8000]))
        out: Dict[str, Any] = {"raw": raw, "rationale": (parsed or {}).get("rationale")}
        for key in ("correctness", "relevance", "completeness"):
            try:
                v = float((parsed or {}).get(key))
                out[key] = v if 1 <= v <= 5 else None
            except (TypeError, ValueError):
                out[key] = None
        return out

    def groundedness(self, answer: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        blocks, used = [], 0
        for i, ev in enumerate(evidence, 1):
            text = ev.get("text") or ev.get("content")
            if not text:
                continue
            block = f"[{ev.get('label') or f'E{i}'}] {ev.get('path')}:{ev.get('start_line')}-{ev.get('end_line')}\n{text}"
            if used + len(block) > self.max_evidence_chars:
                break
            blocks.append(block)
            used += len(block)
        if not blocks:
            return {"groundedness": None, "note": "no evidence text"}
        with get_tracer().span("eval.judge.groundedness"):
            parsed, raw = self._ask(GROUNDED.format(evidence="\n\n".join(blocks), answer=answer[:8000]))
        weights = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}
        claims = [c for c in (parsed or {}).get("claims") or [] if isinstance(c, dict) and str(c.get("verdict", "")).lower() in weights]
        if not claims:
            return {"groundedness": None, "raw": raw, "note": "no claims parsed"}
        return {"groundedness": round(sum(weights[str(c["verdict"]).lower()] for c in claims) / len(claims), 3),
                "n_claims": len(claims), "n_unsupported": sum(str(c["verdict"]).lower() == "unsupported" for c in claims),
                "claims": claims, "raw": raw}
