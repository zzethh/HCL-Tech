"""Compare re-ranking and context strategies on the same retrieval candidates (results in evaluation/runs/s3_rerank_comparison)."""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.expanduser("~/.codesense_pkg"))
os.environ.setdefault("CODESENSE_QDRANT_URL", "http://127.0.0.1:6333")
import yaml  # noqa: E402

from codesense.evaluation.metrics import retrieval_metrics  # noqa: E402
from codesense.evaluation.run_eval import _history  # noqa: E402
from codesense.generation.config import get_settings  # noqa: E402
from codesense.generation.rerank import ContextBuilder, CrossEncoderReranker, LLMReranker  # noqa: E402
from codesense.mock_upstream.retriever import MockRetriever  # noqa: E402

OUT = "/storage/jyoti1/HCL-Tech/evaluation/runs/s3_rerank_comparison/results.json"
s = get_settings()
items = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "questions.yaml")))["items"]
retriever = MockRetriever()
cands = {}
for it in items:
    got = retriever.retrieve(it["question"], history=_history(it))
    cands[it["id"]] = got
print("candidates cached", flush=True)

ce = CrossEncoderReranker(s.reranker_model)
llm = LLMReranker("Qwen/Qwen3-Reranker-4B")
variants = {
    "A_rrf_only": dict(reranker=None, use_features=False, expand=False, select=False),
    "B_cross_encoder": dict(reranker=ce, use_features=False, expand=False, select=False),
    "C_llm_reranker": dict(reranker=llm, use_features=False, expand=False, select=False),
    "D_ce+features": dict(reranker=ce, use_features=True, expand=False, select=False),
    "E_ce+features+expand": dict(reranker=ce, use_features=True, expand=True, select=False),
    "F_ce+features+expand+select": dict(reranker=ce, use_features=True, expand=True, select=True),
    "G_llm+features+expand+select": dict(reranker=llm, use_features=True, expand=True, select=True),
    "H_ce+expand+select (no features)": dict(reranker=ce, use_features=False, expand=True, select=True),
}
results = {}
for name, kw in variants.items():
    b = ContextBuilder(settings=s, search=retriever, **kw)
    rows, lat, best = [], [], {}
    for it in items:
        got = cands[it["id"]]
        t0 = time.perf_counter()
        ctx = b.build(it["question"], got["candidates"], got["route"])
        lat.append((time.perf_counter() - t0) * 1000)
        best[it["id"]] = ctx.best_score
        if it.get("expected_evidence"):
            m = retrieval_metrics(ctx.evidence, it["expected_evidence"], ks=(1, 3, 5, 8))
            m["id"] = it["id"]
            rows.append(m)
    agg = {k: round(statistics.fmean(r[k] for r in rows), 4) for k in ("recall@1", "recall@3", "recall@5", "recall@8", "ndcg@5", "ndcg@8", "mrr")}
    agg["p50_ms"] = round(sorted(lat)[len(lat) // 2], 1)
    results[name] = {"agg": agg, "per_q": {r["id"]: round(r["recall@8"], 3) for r in rows}, "best_score": best}
    print(f"{name:36s} {agg}", flush=True)
json.dump(results, open(OUT, "w"), indent=1)
