"""Mock hybrid retriever: what the team's retrieval stage is expected to hand to re-ranking.

question -> team QueryProcessor (route, rewrite, sub-queries with modalities and a graph flag)
each sub-query -> Qdrant dense (bge-m3) + BM25 (code-aware tokens), filtered by modality where it is exact
detected symbols -> exact symbol / file-path lookup
use_graph -> one hop on the NetworkX graph from the best hits
all ranked lists -> reciprocal rank fusion (k=60) -> top-k candidates

Candidates are the team's standard chunk dicts plus a "retrieval" entry with the fused score and
which lists found the chunk. Replace this class with the real retriever; re-ranking only needs that shape.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .stand_ins import install

install()

from ..retrieval.query_processor import QueryProcessor  # noqa: E402  (team code)
from .build import COLLECTION, EMBED_MODEL, WORKDIR, embed_text  # noqa: E402

KIND_FOR_MODALITY = {"image": {"image"}, "log": {"log"}}
STOP = set("the a an of to in on for and or is are was be by with what which how does do where why who it this that".split())
RRF_K = 60


def tokens(text: str) -> list[str]:
    out = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        low = word.lower()
        if low not in STOP:
            out.append(low)
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", word).replace("_", " ").split()
        if len(parts) > 1:
            out += [p.lower() for p in parts if len(p) > 1 and p.lower() not in STOP]
    return out


def rrf(lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in lists:
        for rank, cid in enumerate(ranked):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return scores


class MockRetriever:
    def __init__(self, workdir: Path = WORKDIR, qdrant_url: str | None = None) -> None:
        import networkx as nx
        from rank_bm25 import BM25Okapi

        self.chunks = [json.loads(line) for line in open(workdir / "chunks.jsonl", encoding="utf-8")]
        for c in self.chunks:
            c.pop("vector", None)
        self.by_id = {c["id"]: c for c in self.chunks}
        self.ids = [c["id"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokens(embed_text(c)) for c in self.chunks])
        self.graph = nx.node_link_graph(json.loads((workdir / "graph.json").read_text()), edges="edges")
        self.symbols: dict[str, list[str]] = {}
        for c in self.chunks:
            if c["symbol"]:
                for key in {c["symbol"].lower(), c["symbol"].rsplit(".", 1)[-1].lower()}:
                    self.symbols.setdefault(key, []).append(c["id"])
        url = qdrant_url or os.environ.get("CODESENSE_QDRANT_URL")
        from qdrant_client import QdrantClient

        self.qdrant = QdrantClient(url=url) if url else QdrantClient(path=str(workdir / "qdrant_local"))
        self._model = None
        self.router = QueryProcessor()

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBED_MODEL, device="cuda")
            self._model.half()
        return self._model

    def _dense(self, text: str, kinds: set[str] | None, n: int) -> list[str]:
        from qdrant_client import models

        vector = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        flt = models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchAny(any=sorted(kinds)))]) if kinds else None
        res = self.qdrant.query_points(COLLECTION, query=vector, limit=n, query_filter=flt, with_payload=False)
        return [str(p.id) for p in res.points]

    def _bm25(self, text: str, kinds: set[str] | None, n: int) -> list[str]:
        scores = self.bm25.get_scores(tokens(text))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0 or len(out) >= n:
                break
            if not kinds or self.chunks[i]["kind"] in kinds:
                out.append(self.ids[i])
        return out

    def _symbols(self, symbols: list[str]) -> list[str]:
        out = []
        for s in symbols:
            s = s.strip("`").lower()
            out += self.symbols.get(s, []) + self.symbols.get(s.rsplit(".", 1)[-1], [])
            if "/" in s or s.endswith(".py"):
                out += [c["id"] for c in self.chunks if c["path"].lower().endswith(s)][:20]
        return list(dict.fromkeys(out))

    def lookup(self, text: str, k: int = 12) -> list[dict]:
        """Second-hop lookup used by evidence expansion: exact symbols named in text, then BM25 over text."""
        names = [t for t in re.findall(r"[A-Za-z_][\w./]*", text) if len(t) > 4]
        exact = self._symbols(names)
        # chunks that literally mention an UPPER_SNAKE setting or a dotted name (e.g. ENABLE_PLUGINS_URL)
        literal = [w for w in names if "_" in w and w.isupper() or "." in w]
        mentions = [c["id"] for c in self.chunks if any(w in c["text"] for w in literal) and c["kind"] not in {"doc", "log", "image"}][:k]
        ranked = list(dict.fromkeys(exact[:k] + mentions + self._bm25(text, None, k)))
        return [self.by_id[i] for i in ranked[: 2 * k]]

    def retrieve(self, question: str, history: list | None = None, k: int = 40, per_list: int = 30) -> dict[str, Any]:
        decision, rewritten, subs, was_rewritten, was_decomposed = self.router.process(question, history or [])
        lists: list[list[str]] = []
        sources: dict[str, list[str]] = {}
        for n, sq in enumerate(subs):
            kinds = set().union(*(KIND_FOR_MODALITY.get(m, set()) for m in sq.target_modalities)) or None
            if kinds and len(sq.target_modalities) > 1:
                kinds = None  # a mixed sub-query must not be restricted to one modality
            for name, ranked in ((f"dense:{n}", self._dense(sq.text, kinds, per_list)), (f"bm25:{n}", self._bm25(sq.text, kinds, per_list))):
                lists.append(ranked)
                for cid in ranked:
                    sources.setdefault(cid, []).append(name)
        sym = self._symbols(decision.detected_symbols)
        if sym:
            lists.append(sym)
            for cid in sym:
                sources.setdefault(cid, []).append("symbol")
        fused = rrf(lists)
        if any(sq.use_graph for sq in subs):
            seeds = sorted(fused, key=lambda c: -fused[c])[:8]
            hop = []
            for s in seeds:
                for nb in list(self.graph.successors(s)) + list(self.graph.predecessors(s)):
                    if nb not in hop and nb not in seeds:
                        hop.append(nb)
            hop = hop[:per_list]
            lists.append(hop)
            for cid in hop:
                sources.setdefault(cid, []).append("graph")
            fused = rrf(lists)
        top = sorted(fused, key=lambda c: -fused[c])[:k]
        candidates = [{**self.by_id[cid], "retrieval": {"rrf": round(fused[cid], 5), "rank": i + 1, "found_by": sources.get(cid, [])}}
                      for i, cid in enumerate(top)]
        route = asdict(decision)
        route["route"] = decision.route.value if hasattr(decision.route, "value") else str(decision.route)
        return {"route": route, "rewritten_query": rewritten, "was_rewritten": was_rewritten,
                "sub_queries": [asdict(s) for s in subs], "candidates": candidates}
