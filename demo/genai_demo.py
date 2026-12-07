"""CodeSense: Jyoti's slice, live demo (re-ranking, grounded generation, conflicts, memory, guardrails, tracing, evaluation).

    PYTHONPATH=~/.codesense_pkg streamlit run demo/genai_demo.py --server.port 8611 --server.fileWatcherType none
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/.codesense_pkg"))
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="CodeSense: generation, evaluation, guardrails", layout="wide")


@st.cache_resource(show_spinner="Loading retriever, re-ranker and memory ...")
def pipeline():
    from codesense.generation.pipeline import Pipeline

    return Pipeline()


@st.cache_data
def questions():
    return yaml.safe_load((REPO / "evaluation/questions.yaml").read_text())["items"]


TASKS = {"Chat": "chat", "Flow": "flow", "Impact": "impact", "Architecture (diagram vs code)": "architecture",
         "Root cause (logs)": "root_cause", "Security": "security", "Generate tests": "generate_tests"}
TASK_OF = {"flow": "Flow", "impact": "Impact", "root_cause": "Root cause (logs)", "security": "Security"}

with st.sidebar:
    st.header("CodeSense · Jyoti's slice")
    st.caption("InvenTree @ 1cfb5b6 · mock upstream built from the team's parsers, normalize_all and QueryProcessor")
    p = pipeline()
    s = p.s
    st.markdown(f"**Generator:** `{s.gen_model}` ({s.llm_provider})  \n**Re-ranker:** `{s.reranker_model}`  \n"
                f"**Judge:** `{s.judge_model}`  \n**Memory:** Postgres `{s.database_url.split('@')[-1]}`")
    if st.button("New conversation") or "cid" not in st.session_state:
        st.session_state.cid = p.memory.start("demo", "inventree", "demo") if p.memory else None
        st.session_state.turns = []
    st.caption(f"conversation `{(st.session_state.cid or 'memory off')[:8]}` · {len(st.session_state.turns)} turn(s) stored")
    sample = st.selectbox("Example from the evaluation set", ["(type your own)"] + [f"{q['id']} · {q['question'][:70]}" for q in questions()])

ask_tab, eval_tab = st.tabs(["Ask", "Evaluation results"])

with ask_tab:
    default_q, default_task = "", "Chat"
    if sample != "(type your own)":
        item = next(q for q in questions() if q["id"] == sample.split(" · ")[0])
        default_q = item["question"]
        default_task = "Generate tests" if item.get("endpoint") == "generate-tests" else TASK_OF.get(item.get("analysis_type"), "Chat")
    c1, c2 = st.columns([4, 1])
    question = c1.text_area("Question about the repository", value=default_q, height=90)
    task = c2.selectbox("Task", list(TASKS), index=list(TASKS).index(default_task))
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("router -> retrieval -> re-ranking + expansion -> generation -> verification ..."):
            ans = p.answer(question, task=TASKS[task], conversation_id=st.session_state.cid, user_id="demo").to_api()
        st.session_state.turns.append(question)
        st.session_state.last = ans

    ans = st.session_state.get("last")
    if ans:
        valid = sum(c["valid"] for c in ans["citations"])
        m = st.columns(6)
        m[0].metric("Outcome", "blocked" if ans["blocked"] else "abstained" if ans["abstained"] else "answered")
        m[1].metric("Valid citations", f"{valid}/{len(ans['citations'])}")
        m[2].metric("Conflicts", len(ans["conflicts"]))
        m[3].metric("Route", ans.get("route", {}).get("route", "-"))
        m[4].metric("Latency", f"{ans['latency_ms'] / 1000:.1f} s")
        m[5].metric("Tokens", f"{ans['usage'].get('prompt_tokens', 0)}+{ans['usage'].get('completion_tokens', 0)}")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Answer")
            st.markdown(ans["answer"])
            for f in ans["findings"]:
                st.markdown(f"- **{f['title']}**" + (f" ({f['severity']})" if f.get("severity") else "") + f": {f['detail']}")
            if ans.get("tests") and ans["tests"].get("code"):
                st.caption(f"Generated tests · parses: {ans['tests']['syntax_ok']} · executed: never")
                st.code(ans["tests"]["code"], language="python")
            if ans["conflicts"]:
                st.subheader("Conflicts to resolve")
                for c in ans["conflicts"]:
                    with st.container(border=True):
                        st.markdown(f"**{c['kind']}** · {c['topic']}")
                        a, b = st.columns(2)
                        cite = lambda side: ", ".join(f"`{x['path'].rsplit('/', 1)[-1]}:{x.get('start_line')}`" for x in side["citations"] if x["valid"])  # noqa: E731
                        a.markdown(f"**Side A** {c['side_a']['claim']}  \n{cite(c['side_a'])}")
                        b.markdown(f"**Side B** {c['side_b']['claim']}  \n{cite(c['side_b'])}")
                        st.markdown(f"**Impact:** {c.get('impact') or '-'}  \n**Suggested resolution:** {c.get('resolution') or '-'}")
            st.subheader("Citations")
            for c in ans["citations"]:
                mark = "✅" if c["valid"] else "❌"
                st.markdown(f"{mark} `{c['evidence_id']}` {c.get('path') or ''}:{c.get('start_line') or ''}-{c.get('end_line') or ''}"
                            + (f" — {c.get('note')}" if not c["valid"] else ""))
        with right:
            st.subheader("Evidence the model saw (after re-ranking)")
            st.dataframe([{"id": e["id"], "file": e["path"].rsplit("/", 1)[-1], "lines": f"{e['start_line']}-{e['end_line']}",
                           "kind": e["kind"], "score": e["score"]} for e in ans["evidence"]], hide_index=True, use_container_width=True)
            st.caption(f"Expansion terms (second hop): {', '.join(ans.get('expansion_terms', [])[:8]) or '-'}")
            st.subheader("Memory")
            st.json(ans.get("memory", {}), expanded=False)
            st.subheader("Guardrails")
            if ans["guardrails"]:
                for g in ans["guardrails"]:
                    st.markdown(f"- `{g['stage']}/{g['rule']}` ({g['severity']}): {g['message']}")
            else:
                st.caption("no findings")
            st.subheader("Trace")
            from codesense.observability import format_trace_tree, get_tracer

            spans = get_tracer().memory.get_trace(ans["trace_id"]) or []
            st.code(format_trace_tree(spans) or "-", language="text")

with eval_tab:
    all_runs = sorted((REPO / "evaluation/runs").glob("pipeline_judged_*"))
    runs = [r for r in all_runs if (r / "summary.json").exists()]
    live = [r for r in all_runs if not (r / "summary.json").exists() and (r / "results.jsonl").exists()]
    base = sorted((REPO / "evaluation/runs").glob("s2_baseline_retrieval_*"))
    if live:
        rows = [json.loads(line)["metrics"] for line in (live[-1] / "results.jsonl").read_text().splitlines() if line.strip()]
        done = [r for r in rows if r.get("passed") is not None]
        st.subheader(f"Run in progress · {live[-1].name}")
        st.progress(len(rows) / len(questions()), text=f"{len(rows)}/{len(questions())} questions · "
                    f"{sum(r['passed'] for r in done)}/{len(done)} passed so far")
        st.dataframe([{k: r.get(k) for k in ("id", "category", "passed", "keyword_coverage", "recall@5", "mrr", "n_conflicts",
                                              "correctness", "groundedness", "citation_validity", "fail_reason")} for r in rows],
                     hide_index=True, use_container_width=True)
    if (REPO / "evaluation/runs/s3_rerank_comparison/results.json").exists():
        st.subheader("Re-ranking strategies (same 18 questions, same candidates)")
        res = json.loads((REPO / "evaluation/runs/s3_rerank_comparison/results.json").read_text())
        st.dataframe([{"variant": k, **v["agg"]} for k, v in res.items()], hide_index=True, use_container_width=True)
    if runs:
        run = runs[-1]
        summ = json.loads((run / "summary.json").read_text())
        st.subheader(f"End-to-end evaluation · {run.name}")
        cols = st.columns(5)
        cols[0].metric("Pass rate", f"{summ.get('pass_rate', {}).get('mean', 0):.2f}")
        cols[1].metric("Judge correctness", f"{(summ['answers']['correctness']['mean'] or 0):.2f} / 5")
        cols[2].metric("Groundedness", f"{(summ['answers']['groundedness']['mean'] or 0):.2f}")
        cols[3].metric("Citation validity", f"{(summ['answers']['citation_validity']['mean'] or 0):.2f}")
        cols[4].metric("Context recall@8", f"{(summ['retrieval']['recall@10']['mean'] or 0):.2f}")
        import csv

        st.dataframe(list(csv.DictReader(open(run / "results.csv"))), use_container_width=True)
        for fig in sorted((run / "figures").glob("*.png")):
            st.image(str(fig), caption=fig.stem)
    elif base:
        st.info("End-to-end run not finished yet; showing the retrieval baseline.")
        st.json(json.loads((base[-1] / "summary.json").read_text())["retrieval"])
