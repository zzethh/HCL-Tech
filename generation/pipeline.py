"""End-to-end answering: memory -> router + retrieval -> re-ranking/context -> evidence gate -> generation -> memory.

The API team calls one method per endpoint:

    pipe = Pipeline(retriever=team_retriever)          # anything with .retrieve(question, history) and .lookup(text, k)
    pipe.answer(question, task="chat", conversation_id=cid, user_id=uid).to_api()      # POST /api/chat
    pipe.answer(question, task="security" | "root_cause" | "architecture" | ...)       # POST /api/analyze
    pipe.answer(question, task="generate_tests", target="path.py::func")              # POST /api/generate-tests

Without a retriever argument it uses the mock retriever over InvenTree (mock_upstream/).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from ..observability.tracing import STAGE_LATENCY, get_tracer
from .answer import Answer, Generator
from .config import Settings, get_settings
from .memory import MemoryStore, identifiers
from .rerank import ContextBuilder

log = logging.getLogger("codesense.pipeline")


class Pipeline:
    def __init__(self, retriever: Any = None, settings: Optional[Settings] = None, generator: Optional[Generator] = None,
                 memory: Any = "settings") -> None:
        self.s = settings or get_settings()
        if retriever is None:
            from ..mock_upstream.retriever import MockRetriever

            retriever = MockRetriever()
        self.retriever = retriever
        self.builder = ContextBuilder(self.s, search=retriever)
        self.generator = generator or Generator(settings=self.s)
        if memory == "settings":
            try:
                memory = MemoryStore(self.s.database_url, self.s.memory_window)
            except Exception as exc:  # memory is optional; answering must still work without the database
                log.warning("memory disabled: %s", exc)
                memory = None
        self.memory = memory

    def answer(self, question: str, task: str = "chat", target: Optional[str] = None, history: Optional[List[Dict[str, str]]] = None,
               conversation_id: Optional[str] = None, user_id: str = "anonymous", repo_id: str = "inventree") -> Answer:
        tracer = get_tracer()
        with tracer.span("pipeline", task=task, conversation_id=conversation_id or "") as span:
            mem = {"turns": history or [], "summary": "", "terms": []}
            if conversation_id and self.memory is not None and not history:
                mem = self.memory.history(conversation_id)
            terms = mem["terms"] or [t for turn in mem["turns"][-2:] for t in identifiers(turn.get("assistant", ""))]
            facts = self.memory.facts(user_id, repo_id, question) if self.memory is not None else []
            if mem["summary"]:
                facts = [f"Earlier in this conversation: {mem['summary']}"] + facts

            t0 = time.perf_counter()
            with tracer.span("retrieval") as rs:
                got = self.retriever.retrieve(question, history=_chat_turns(mem["turns"]))
                rs.set_attributes(route=got["route"].get("route"), candidates=len(got["candidates"]))
            STAGE_LATENCY.observe(time.perf_counter() - t0, stage="retrieval")

            ctx = self.builder.build(f"{question} {target or ''}".strip(), got["candidates"], got["route"], memory_terms=terms)
            gate = self.s.evidence_gate
            if gate is not None and ctx.best_score is not None and ctx.best_score < gate:
                ans = Answer(answer=f"I don't have enough evidence in the repository to answer this (best evidence score "
                                    f"{ctx.best_score:.2f} is below the threshold {gate}).", task=task, abstained=True,
                             abstain_reason="evidence gate", evidence=ctx.evidence)
            else:
                ans = self.generator.generate(question, ctx.evidence, task, history=mem["turns"], facts=facts, target=target)
            ans.trace_id = span.trace_id
            ans.extra.update({"route": got["route"], "rewritten_query": got.get("rewritten_query"),
                              "expansion_terms": ctx.expansion_terms, "evidence_best_score": ctx.best_score,
                              "memory": {"turns_used": len(mem["turns"]), "facts_used": len(facts), "terms": terms}})
            if conversation_id and self.memory is not None:
                self.memory.add_turn(conversation_id, question, ans.answer, ans.citations, got.get("rewritten_query") or "", span.trace_id)
            return ans


def _chat_turns(turns: List[Dict[str, Any]]) -> list:
    if not turns:
        return []
    from ..mock_upstream.stand_ins import install

    install()
    from ..retrieval.models import ChatTurn  # team model (in-memory stand-in until committed)

    return [ChatTurn(user_query=t["user"], assistant_answer=t["assistant"], rewritten_query=t.get("rewritten_query") or "",
                     citations=t.get("citations") or []) for t in turns]
