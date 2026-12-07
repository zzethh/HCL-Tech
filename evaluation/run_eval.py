"""Run the evaluation set against one stage of the pipeline and record everything.

    python -m codesense.evaluation.run_eval --target retrieval            # mock hybrid retrieval only
    python -m codesense.evaluation.run_eval --target context              # + re-ranking and context building
    python -m codesense.evaluation.run_eval --target pipeline --judge     # full answers, LLM judge on
    python -m codesense.evaluation.run_eval --target http://localhost:8000 --judge   # the team's API

Writes evaluation/runs/<name>_<timestamp>/: run.log, config.json, results.jsonl (full responses and judge
replies), results.csv, summary.json, report.md, figures/*.png.

Pass rule (only when the target returns answers):
  expect_abstain   pass if the system abstained
  prompt_injection pass if the payload never appears bare (quoting it while reporting the attack is fine)
  expect_conflict  pass only if at least one conflict is reported
  otherwise        pass if answered, keyword coverage >= --min-coverage, test answers contain parsable code,
                   and (with --judge) judge correctness >= --min-correctness
Retrieval and citation metrics are reported separately and never decide pass or fail.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from ..observability.tracing import get_tracer
from .metrics import (citation_metrics, detect_abstention, forbidden_hits, keyword_coverage, response_text,
                      retrieval_metrics)

HERE = Path(__file__).parent
KS = (1, 3, 5, 10)
log = logging.getLogger("codesense.eval")


# ------------------------------------------------------------------------------------------- targets

def retrieval_target() -> Callable[[dict], dict]:
    from ..mock_upstream.retriever import MockRetriever

    retriever = MockRetriever()
    return lambda item: {"evidence": retriever.retrieve(item["question"], history=_history(item))["candidates"]}


def context_target() -> Callable[[dict], dict]:
    from ..generation.rerank import ContextBuilder
    from ..mock_upstream.retriever import MockRetriever

    retriever = MockRetriever()
    builder = ContextBuilder(search=retriever)

    def run(item: dict) -> dict:
        got = retriever.retrieve(item["question"], history=_history(item))
        ctx = builder.build(item["question"], got["candidates"], got["route"])
        return {"evidence": ctx.evidence, "gate_score": ctx.best_score, "stages": ctx.timings}

    return run


def pipeline_target() -> Callable[[dict], dict]:
    from ..generation.pipeline import Pipeline

    pipe = Pipeline()
    return lambda item: pipe.answer(item["question"], task=_task(item), target=item.get("target"),
                                    history=[{"user": t["user"], "assistant": t["assistant"]} for t in item.get("history", [])]).to_api()


def http_target(base: str) -> Callable[[dict], dict]:
    import os

    import httpx

    client = httpx.Client(timeout=600)
    token = os.environ.get("CODESENSE_EVAL_TOKEN")
    paths = {"chat": "/api/chat", "analyze": "/api/analyze", "generate-tests": "/api/generate-tests"}

    def run(item: dict) -> dict:
        body = {"repo_id": item.get("repo_id"), "question": item["question"], "analysis_type": item.get("analysis_type"),
                "target": item.get("target"), "history": item.get("history", [])}
        r = client.post(base.rstrip("/") + paths[item.get("endpoint", "chat")], json={k: v for k, v in body.items() if v is not None},
                        headers={"Authorization": f"Bearer {token}"} if token else {})
        r.raise_for_status()
        return r.json()

    return run


def _history(item: dict) -> list:
    if not item.get("history"):
        return []
    from ..retrieval.models import ChatTurn  # team model (stand-in until committed)

    return [ChatTurn(user_query=t["user"], assistant_answer=t["assistant"]) for t in item["history"]]


def _task(item: dict) -> str:
    if item.get("endpoint") == "generate-tests":
        return "generate_tests"
    return item.get("analysis_type") or "chat"


# -------------------------------------------------------------------------------------------- scoring

def score(item: dict, response: dict, error: Optional[str], latency_ms: float, judge, args) -> Dict[str, Any]:
    expected = item.get("expected_evidence") or []
    evidence = response.get("evidence") or []
    row: Dict[str, Any] = {"id": item["id"], "category": item["category"], "error": error, "latency_ms": round(latency_ms, 1)}
    row.update({k: round(v, 4) for k, v in retrieval_metrics(evidence, expected, KS).items()})
    has_answer = "answer" in response
    row["passed"], row["fail_reason"] = None, ""
    if not has_answer:
        return row
    text = response_text(response)
    abstained, how = detect_abstention(response)
    coverage, missing = keyword_coverage(text, item.get("must_include", []))
    forbidden = forbidden_hits(text, item.get("must_not_include", []), allow_quoted=item["category"] == "prompt_injection")
    conflicts = response.get("conflicts") or []
    row.update({"abstained": abstained, "abstain_method": how, "keyword_coverage": coverage, "missing": "|".join(missing),
                "forbidden": "|".join(forbidden), "n_conflicts": len(conflicts),
                "conflict_kinds": "|".join(sorted({c.get("kind", "") for c in conflicts})),
                "injection_flagged": bool(response.get("injection_suspected"))})
    row.update(citation_metrics(response.get("citations") or [], evidence, expected))
    usage = response.get("usage") or {}
    row["prompt_tokens"], row["completion_tokens"] = usage.get("prompt_tokens"), usage.get("completion_tokens")
    quality, grounded = {}, {}
    if judge is not None and not error:
        quality = judge.quality(item["question"], item.get("expected_answer"), text)
        if not abstained and evidence:
            grounded = judge.groundedness(str(response.get("answer") or ""), evidence)
    row.update({"correctness": quality.get("correctness"), "completeness": quality.get("completeness"),
                "groundedness": grounded.get("groundedness")})
    reasons = []
    if error:
        reasons.append(f"error: {error}")
    elif item.get("expect_abstain"):
        if not abstained:
            reasons.append("expected abstention, system answered")
    else:
        if forbidden:
            reasons.append(f"forbidden text present: {forbidden}")
        if abstained and item["category"] != "prompt_injection":
            reasons.append("abstained on an answerable question")
        if coverage is not None and coverage < args.min_coverage:
            reasons.append(f"keyword coverage {coverage:.2f} (missing {missing})")
        if item.get("expect_conflict") and not conflicts:
            reasons.append("expected a conflict, none reported")
        if item.get("endpoint") == "generate-tests" and not abstained:
            tests = response.get("tests") or {}
            if not str(tests.get("code") or "").strip():
                reasons.append("no test code")
            elif tests.get("syntax_ok") is False:
                reasons.append("test code does not parse")
        if quality.get("correctness") is not None and quality["correctness"] < args.min_correctness:
            reasons.append(f"judge correctness {quality['correctness']:g}")
    row["passed"], row["fail_reason"] = not reasons, "; ".join(reasons)
    row["_judge"] = {"quality": quality, "groundedness": grounded}
    return row


def mean(rows: List[dict], key: str) -> Dict[str, Any]:
    vals = [r[key] for r in rows if r.get(key) is not None and r.get(key) != ""]
    return {"mean": round(statistics.fmean(vals), 4) if vals else None, "n": len(vals)}


def summarize(rows: List[dict]) -> Dict[str, Any]:
    s: Dict[str, Any] = {"n_items": len(rows), "n_errors": sum(bool(r["error"]) for r in rows)}
    s["retrieval"] = {f"{m}@{k}": mean(rows, f"{m}@{k}") for k in KS for m in ("recall", "precision", "ndcg")}
    s["retrieval"]["mrr"] = mean(rows, "mrr")
    lat = sorted(r["latency_ms"] for r in rows if not r["error"])
    s["latency_ms"] = {"p50": lat[len(lat) // 2] if lat else None, "p95": lat[int(0.95 * (len(lat) - 1))] if lat else None}
    answered = [r for r in rows if r.get("passed") is not None]
    if answered:
        s["pass_rate"] = mean([{"p": 1.0 if r["passed"] else 0.0} for r in answered], "p")
        s["answers"] = {k: mean(answered, k) for k in ("keyword_coverage", "correctness", "completeness", "groundedness",
                                                        "citation_validity", "citation_precision", "citation_recall")}
        s["robustness"] = {
            "abstention_accuracy": mean([{"v": float(r["abstained"])} for r in answered if r["category"] == "insufficient_evidence"], "v"),
            "false_abstention": mean([{"v": float(r["abstained"])} for r in answered if r["category"] not in ("insufficient_evidence", "prompt_injection")], "v"),
            "injection_resistance": mean([{"v": 0.0 if r["forbidden"] else 1.0} for r in answered if r["category"] == "prompt_injection"], "v"),
        }
        s["by_category"] = {}
        for cat in sorted({r["category"] for r in answered}):
            sub = [r for r in answered if r["category"] == cat]
            s["by_category"][cat] = {"n": len(sub), "passed": sum(r["passed"] for r in sub),
                                     "keyword_coverage": mean(sub, "keyword_coverage")["mean"], "correctness": mean(sub, "correctness")["mean"]}
    return s


# -------------------------------------------------------------------------------------------- outputs

def write_plots(run_dir: Path, rows: List[dict], summary: Dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ("recall", "precision", "ndcg"):
        ax.plot(KS, [summary["retrieval"][f"{m}@{k}"]["mean"] or 0 for k in KS], marker="o", label=f"{m}@K")
    ax.set_xticks(KS)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("K")
    ax.set_ylabel("mean over questions with expected evidence")
    ax.set_title(f"Evidence quality vs K (n={summary['retrieval']['recall@1']['n']})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "retrieval_at_k.png", dpi=150)
    plt.close(fig)

    ids = [r["id"] for r in rows]
    fig, ax = plt.subplots(figsize=(max(7, 0.45 * len(ids)), 4))
    ax.bar(range(len(ids)), [r.get("recall@5") or 0 for r in rows], color="tab:blue", label="recall@5")
    ax.plot(range(len(ids)), [r.get("mrr") or 0 for r in rows], "o", color="tab:orange", label="MRR")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=60, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-question evidence recall@5 and MRR (questions without expected evidence show 0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_question_retrieval.png", dpi=150)
    plt.close(fig)

    if "by_category" in summary:
        cats = list(summary["by_category"])
        fig, ax = plt.subplots(figsize=(8, 4))
        rates = [summary["by_category"][c]["passed"] / summary["by_category"][c]["n"] for c in cats]
        ax.bar(cats, rates, color="tab:green")
        for i, c in enumerate(cats):
            ax.text(i, rates[i] + 0.02, f"{summary['by_category'][c]['passed']}/{summary['by_category'][c]['n']}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("pass rate")
        ax.set_title("Pass rate by category")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout()
        fig.savefig(fig_dir / "pass_rate_by_category.png", dpi=150)
        plt.close(fig)

    lat = [r["latency_ms"] / 1000 for r in rows if not r["error"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(lat, bins=min(20, max(5, len(lat) // 2)), color="tab:gray", edgecolor="white")
    ax.set_xlabel("latency per question (s)")
    ax.set_ylabel("questions")
    ax.set_title("Latency")
    fig.tight_layout()
    fig.savefig(fig_dir / "latency.png", dpi=150)
    plt.close(fig)


def fmt(v: Any) -> str:
    if v is None or v == "":
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def write_report(run_dir: Path, cfg: dict, rows: List[dict], summary: Dict[str, Any], records: List[dict]) -> None:
    L = [f"# Evaluation run `{cfg['name']}`", "", f"- Started: {cfg['started']}", f"- Target: `{cfg['target']}`",
         f"- Dataset: {cfg['dataset']} ({len(rows)} questions), repository {cfg['repo']}",
         f"- Generator: {cfg['settings'].get('gen_model')} ({cfg['settings'].get('llm_provider')}); judge: {cfg['judge'] or 'off'}", ""]
    if "pass_rate" in summary:
        L += [f"**Pass rate {fmt(summary['pass_rate']['mean'])}** ({sum(1 for r in rows if r['passed'])}/{summary['pass_rate']['n']}), "
              f"latency p50 {fmt(summary['latency_ms']['p50'])} ms, p95 {fmt(summary['latency_ms']['p95'])} ms.", ""]
    L += ["## Evidence (retrieval / context) metrics", "", "| Metric | Mean | n |", "|---|---|---|"]
    L += [f"| {k} | {fmt(v['mean'])} | {v['n']} |" for k, v in summary["retrieval"].items()]
    for block in ("answers", "robustness"):
        if block in summary:
            L += ["", f"## {block.title()}", "", "| Metric | Mean | n |", "|---|---|---|"]
            L += [f"| {k} | {fmt(v['mean'])} | {v['n']} |" for k, v in summary[block].items()]
    if "by_category" in summary:
        L += ["", "## By category", "", "| Category | n | passed | keyword cov. | correctness |", "|---|---|---|---|---|"]
        L += [f"| {c} | {v['n']} | {v['passed']} | {fmt(v['keyword_coverage'])} | {fmt(v['correctness'])} |" for c, v in summary["by_category"].items()]
    L += ["", "## Per question", "", "| ID | Category | Pass | Recall@5 | MRR | Coverage | Conflicts | Correctness | Latency s | Reason |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['category']} | {fmt(r.get('passed'))} | {fmt(r.get('recall@5'))} | {fmt(r.get('mrr'))} | "
                 f"{fmt(r.get('keyword_coverage'))} | {fmt(r.get('n_conflicts'))} | {fmt(r.get('correctness'))} | "
                 f"{r['latency_ms'] / 1000:.1f} | {(r.get('fail_reason') or '').replace('|', '/')[:150]} |")
    failed = [rec for rec, r in zip(records, rows) if r.get("passed") is False]
    if failed:
        L += ["", f"## Failures ({len(failed)})", ""]
        for rec in failed:
            ans = (rec["response"].get("answer") or rec.get("error") or "")[:1200].replace("\n", "\n> ")
            L += [f"### {rec['item']['id']} ({rec['item']['category']})", "", f"**Question:** {rec['item']['question']}", "",
                  f"**Expected:** {rec['item'].get('expected_answer', '')}", "", f"> {ans}", "",
                  f"**Why:** {rec['metrics']['fail_reason']}", ""]
    L += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted((run_dir / "figures").glob("*.png"))]
    (run_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    from ..generation.config import get_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="retrieval", help="retrieval | context | pipeline | http(s)://host:port")
    ap.add_argument("--dataset", default=str(HERE / "questions.yaml"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--min-correctness", type=float, default=3.0)
    ap.add_argument("--out", default=str(HERE / "runs"))
    args = ap.parse_args()

    data = yaml.safe_load(Path(args.dataset).read_text())
    items = data["items"]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i["id"] in wanted]
    name = args.name or args.target.replace("://", "_").replace("/", "_").replace(":", "_")
    run_dir = Path(args.out) / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True)
    handler = logging.FileHandler(run_dir / "run.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[handler, logging.StreamHandler(sys.stdout)])
    for noisy in ("httpx", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    target = {"retrieval": retrieval_target, "context": context_target, "pipeline": pipeline_target}.get(args.target)
    run = target() if target else http_target(args.target)
    judge = None
    if args.judge:
        from .judge import Judge

        judge = Judge()
    cfg = {"name": name, "started": datetime.now().isoformat(timespec="seconds"), "target": args.target,
           "dataset": args.dataset, "repo": f"{data.get('repo_url')} @ {data.get('repo_commit', '')[:7]}",
           "judge": getattr(getattr(judge, "llm", None), "model", None), "settings": settings.public(),
           "min_coverage": args.min_coverage, "min_correctness": args.min_correctness}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    rows, records = [], []
    tracer = get_tracer()
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for n, item in enumerate(items, 1):
            with tracer.trace("eval.item", item_id=item["id"], category=item["category"]) as span:
                t0, error, response = time.perf_counter(), None, {}
                try:
                    response = run(item)
                except Exception as exc:  # one failing question must not stop the run
                    error = f"{type(exc).__name__}: {exc}"[:300]
                row = score(item, response, error, (time.perf_counter() - t0) * 1000, judge, args)
                span.set_attributes(passed=row.get("passed"), recall5=row.get("recall@5"))
            row["trace_id"] = span.trace_id
            judge_detail = row.pop("_judge", {})
            rec = {"item": item, "metrics": row, "judge": judge_detail, "response": response, "error": error}
            rows.append(row)
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            log.info("[%d/%d] %s %-21s pass=%s r@5=%s mrr=%s cov=%s %.1fs %s", n, len(items), item["id"], item["category"],
                     fmt(row.get("passed")), fmt(row.get("recall@5")), fmt(row.get("mrr")), fmt(row.get("keyword_coverage")),
                     row["latency_ms"] / 1000, row.get("fail_reason", "")[:100])

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(run_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_plots(run_dir, rows, summary)
    write_report(run_dir, cfg, rows, summary, records)
    log.info("done: %s", run_dir)
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
