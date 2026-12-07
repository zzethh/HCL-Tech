"""Build the mock upstream for one repository, using the team's own parsing and normalisation code.

    python -m codesense.mock_upstream.build                # InvenTree @ 1cfb5b6, captions from cache
    python -m codesense.mock_upstream.build --caption      # also caption uncached images with the VLM

Steps
  1. sparse checkout of the target repository at a fixed commit (outside this git repo)
  2. copy the synthetic artefacts (log, test report, broken plugin, injected notes) into it under codesense_mock/
  3. parse every file with the team parsers in parsing/  (missing team modules come from stand_ins)
  4. adapt parser chunks to the keys normalize.py reads, then call the team's normalize_all()
  5. images: VLM captions in the key-value form normalize.py expects (cached in data/image_captions.json)
  6. NetworkX graph of imports, calls, inheritance, stack frames, test refs and diagram relations
  7. bge-m3 dense vectors into Qdrant (CODESENSE_QDRANT_URL, else an embedded local Qdrant)

Outputs in $CODESENSE_MOCK_DIR (default /storage/jyoti1/codesense_mock): chunks.jsonl, graph.json, build_summary.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

from .stand_ins import install

install()

from ..normalize import normalize_all  # noqa: E402  (team code)
from ..parsing import api_spec, code, docs, image, logs, sql, test_report  # noqa: E402  (team code)
from ..repository.models import Category, FileRecord  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
WORKDIR = Path(os.environ.get("CODESENSE_MOCK_DIR", "/storage/jyoti1/codesense_mock"))
REPO_URL = "https://github.com/inventree/InvenTree.git"
REPO_COMMIT = "1cfb5b60e447c551ff46569c1568f67d09167ef6"
REPO_ID = "inventree"
SPARSE = [
    "/README.md", "/LICENSE",
    "/src/backend/InvenTree/plugin/", "/src/backend/InvenTree/part/", "/src/backend/InvenTree/stock/",
    "/src/backend/InvenTree/InvenTree/",
    "/docs/docs/plugins/", "/docs/docs/api/", "/docs/docs/part/", "/docs/docs/stock/", "/docs/docs/assets/images/plugin/",
    "!/src/backend/InvenTree/*/migrations/", "!/src/backend/InvenTree/*/fixtures/",
    "!/src/backend/InvenTree/InvenTree/static/", "!/src/backend/InvenTree/InvenTree/locale/",
]
COLLECTION = f"mock_chunks_{REPO_ID}"
EMBED_MODEL = "BAAI/bge-m3"

LANG = {".py": "python", ".js": "javascript", ".ts": "typescript", ".go": "go", ".java": "java", ".php": "php"}
DOC_EXT = {".md", ".rst", ".txt", ".yaml", ".yml", ".toml", ".ini", ".json", ".cfg"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}
PARSERS = {Category.SOURCE_CODE: code.parse, Category.DOC_CONFIG: docs.parse, Category.IMAGE: image.parse,
           Category.API_SPEC: api_spec.parse, Category.SQL: sql.parse, Category.LOG: logs.parse,
           Category.TEST_REPORT: test_report.parse}


def checkout(dest: Path) -> None:
    if (dest / ".git").exists() and subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True,
                                                   text=True).stdout.strip() == REPO_COMMIT:
        return
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    git = ["git", "-C", str(dest)]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["remote", "add", "origin", REPO_URL], check=True)
    subprocess.run(git + ["sparse-checkout", "init", "--no-cone"], check=True)
    (dest / ".git/info/sparse-checkout").write_text("\n".join(SPARSE) + "\n")
    subprocess.run(git + ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", REPO_COMMIT], check=True)
    subprocess.run(git + ["checkout", "-q", "FETCH_HEAD"], check=True)


def categorize(rel: str, path: Path) -> FileRecord | None:
    ext = path.suffix.lower()
    if ext in LANG:
        return FileRecord(rel, Category.SOURCE_CODE, LANG[ext])
    if ext in IMG_EXT:
        return FileRecord(rel, Category.IMAGE)
    if ext == ".log":
        return FileRecord(rel, Category.LOG)
    if ext == ".sql":
        return FileRecord(rel, Category.SQL)
    if ext == ".xml" and b"<testsuite" in path.read_bytes()[:4000]:
        return FileRecord(rel, Category.TEST_REPORT)
    if ext in DOC_EXT:
        head = path.read_bytes()[:2000].lower()
        if ext in {".yaml", ".yml", ".json"} and (b"openapi" in head or b"swagger" in head):
            return FileRecord(rel, Category.API_SPEC)
        return FileRecord(rel, Category.DOC_CONFIG)
    return None  # html templates, css, binaries: reported as unsupported


def to_normalize_input(pf, captions: dict) -> list[dict]:
    """Parser chunks -> dicts normalize.py understands.

    Integration notes for the team: the parser keeps the symbol in chunk.meta["symbol"] (normalize reads a
    top-level "symbol"/"name"), and per-chunk imports/calls live in pf.refs (normalize reads "imports"/"calls").
    """
    if pf.category == Category.IMAGE and pf.path in captions:
        return [{"image": pf.path, **captions[pf.path]}]
    imports = sorted({r.target for r in pf.refs if r.kind == "import"})
    out = []
    for c in pf.chunks:
        d = {**c.meta, "file": c.file, "kind": c.kind, "text": c.text, "start_line": c.start_line,
             "end_line": c.end_line, "title": c.title}
        symbol = c.meta.get("symbol")
        if symbol:
            d["symbol"] = symbol
            d["calls"] = sorted({r.target for r in pf.refs if r.kind == "call" and r.meta.get("caller") == symbol})[:100]
            if "." in symbol and c.kind == "method":
                d["parent_symbol"] = symbol.rsplit(".", 1)[0]
        if pf.category == Category.SOURCE_CODE:
            d["imports"] = imports
        out.append(d)
    return out


CAPTION_PROMPT = """You are the vision step of a code-repository indexer. Describe this image from a software repository.
Reply with JSON only:
{"type": "architecture_diagram | dataflow_diagram | workflow_diagram | erd | screenshot | logo | other",
 "description": "2-4 sentences: what it shows and what it is for",
 "components": ["every labelled box, code element, UI element or entity, using the exact text shown"],
 "connections": [{"from": "component", "to": "component", "label": "arrow text or empty"}]}
Use the exact identifiers visible in the image. Leave connections empty if there are no arrows."""


def caption_images(root: Path, files: list[str], cache_path: Path, model: str) -> dict:
    import httpx

    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [f for f in files if f not in cache and Path(f).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    for i, rel in enumerate(todo, 1):
        img = base64.b64encode((root / rel).read_bytes()).decode()
        t0 = time.time()
        try:
            r = httpx.post("http://localhost:11434/api/chat", timeout=300, json={
                "model": model, "stream": False, "think": False, "format": "json",
                "options": {"temperature": 0, "num_ctx": 8192},
                "messages": [{"role": "user", "content": CAPTION_PROMPT, "images": [img]}]})
            r.raise_for_status()
            kv = json.loads(r.json()["message"]["content"])
        except Exception as exc:  # one bad image must not stop the build
            print(f"  caption failed {rel}: {exc}")
            continue
        cache[rel] = {"type": kv.get("type"), "description": kv.get("description", ""),
                      "components": kv.get("components", []), "connections": kv.get("connections", []),
                      "captioned_by": model}
        cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        print(f"  [{i}/{len(todo)}] {rel} {time.time() - t0:.1f}s")
    return cache


def module_to_path(module: str, paths: set[str]) -> str | None:
    tail = module.replace(".", "/")
    for candidate in (f"src/backend/InvenTree/{tail}.py", f"src/backend/InvenTree/{tail}/__init__.py"):
        if candidate in paths:
            return candidate
    return None


def build_graph(chunks: list[dict], parsed: list) -> "nx.DiGraph":
    """Chunk-level graph. Edge kinds: imports, calls, inherits, stack_frame, test_ref, diagram, depicts."""
    import networkx as nx

    g = nx.DiGraph()
    paths = {c["path"] for c in chunks}
    by_file: dict[str, list[dict]] = {}
    by_symbol: dict[str, list[str]] = {}
    for c in chunks:
        g.add_node(c["id"], path=c["path"], kind=c["kind"], symbol=c["symbol"], start=c["start_line"], end=c["end_line"])
        by_file.setdefault(c["path"], []).append(c)
        if c["symbol"]:
            for key in {c["symbol"], c["symbol"].rsplit(".", 1)[-1]}:
                by_symbol.setdefault(key, []).append(c["id"])

    def chunk_at(path: str, line: int | None) -> str | None:
        hits = [c for c in by_file.get(path, []) if line and c["start_line"] <= line <= c["end_line"]]
        return min(hits, key=lambda c: c["end_line"] - c["start_line"])["id"] if hits else None

    for c in chunks:
        for module in c["imports"]:
            target = module_to_path(module, paths)
            for t in by_file.get(target or "", [])[:1]:
                g.add_edge(c["id"], t["id"], kind="imports")
        for call in c["calls"]:
            for t in by_symbol.get(call.rsplit(".", 1)[-1], [])[:3]:
                if t != c["id"]:
                    g.add_edge(c["id"], t, kind="calls")
    for pf in parsed:
        for ref in pf.refs:
            src = chunk_at(pf.path, ref.line)
            if not src:
                continue
            if ref.kind == "inherits":
                for t in by_symbol.get(ref.target.rsplit(".", 1)[-1], [])[:2]:
                    g.add_edge(src, t, kind="inherits")
            elif ref.kind == "stack_frame":
                fpath = re.sub(r"^.*?/(src/backend/|codesense_mock/)", lambda m: m.group(1), ref.target)
                t = chunk_at(fpath, ref.meta.get("line_no"))
                if t:
                    g.add_edge(src, t, kind="stack_frame")
            elif ref.kind == "test_ref":
                for t in by_symbol.get(ref.target.rsplit(".", 1)[-1], [])[:2]:
                    g.add_edge(src, t, kind="test_ref")
    for c in chunks:  # diagrams: connect the image to code whose symbol matches a component name
        if c["kind"] != "image":
            continue
        for entity in c["entities"]:
            key = re.sub(r"[^a-z0-9]", "", entity.lower())
            for sym, ids in by_symbol.items():
                if key and len(key) >= 5 and re.sub(r"[^a-z0-9]", "", sym.lower()) == key:
                    for t in ids[:3]:
                        g.add_edge(c["id"], t, kind="depicts", entity=entity)
    return g


def index_qdrant(chunks: list[dict]) -> int:
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    url = os.environ.get("CODESENSE_QDRANT_URL")
    client = QdrantClient(url=url) if url else QdrantClient(path=str(WORKDIR / "qdrant_local"))
    model = SentenceTransformer(EMBED_MODEL, device="cuda")
    model.half()
    texts = [embed_text(c) for c in chunks]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
    points = [models.PointStruct(id=c["id"], vector=v.tolist(), payload={k: c[k] for k in c if k != "vector"})
              for c, v in zip(chunks, vectors)]
    for i in range(0, len(points), 256):
        client.upsert(COLLECTION, points[i:i + 256])
    return len(points)


def embed_text(c: dict) -> str:
    head = c["path"] + (f" :: {c['symbol']}" if c["symbol"] else "")
    return f"{head}\n{c['text']}"[:6000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caption", action="store_true", help="caption uncached images with the local VLM")
    ap.add_argument("--vlm", default="qwen3.8:27b")
    ap.add_argument("--no-index", action="store_true", help="skip embeddings + Qdrant")
    args = ap.parse_args()

    root = WORKDIR / REPO_ID
    checkout(root)
    synthetic = DATA / "synthetic"
    for src in synthetic.rglob("*"):
        if src.is_file():
            dst = root / src.relative_to(synthetic)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)
    cache_path = DATA / "image_captions.json"
    captions = caption_images(root, files, cache_path, args.vlm) if args.caption else (
        json.loads(cache_path.read_text()) if cache_path.exists() else {})

    parsed, unsupported, failures = [], [], []
    for rel in files:
        rec = categorize(rel, root / rel)
        if rec is None:
            unsupported.append(rel)
            continue
        try:
            parsed.append(PARSERS[rec.category](root / rel, rel, rec))
        except Exception as exc:  # same policy as the team pipeline: one bad file never stops the run
            failures.append(f"{rel}: {type(exc).__name__}: {str(exc)[:120]}")

    items = [d for pf in parsed for d in to_normalize_input(pf, captions)]
    chunks, skipped = normalize_all(items, repo_id=REPO_ID)
    graph = build_graph(chunks, parsed)

    import networkx as nx

    with open(WORKDIR / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (WORKDIR / "graph.json").write_text(json.dumps(nx.node_link_data(graph, edges="edges")))
    n_indexed = 0 if args.no_index else index_qdrant(chunks)
    summary = {
        "repo": REPO_URL, "commit": REPO_COMMIT, "files": len(files), "parsed_files": len(parsed),
        "unsupported_files": len(unsupported), "unsupported_by_ext": dict(Counter(Path(u).suffix for u in unsupported)),
        "parse_failures": failures, "chunks": len(chunks), "chunks_by_kind": dict(Counter(c["kind"] for c in chunks)),
        "skipped_by_normalize": dict(Counter(s["reason"] for s in skipped)),
        "images_captioned": sum(1 for c in chunks if c["kind"] == "image" and c["entities"]),
        "graph_nodes": graph.number_of_nodes(), "graph_edges": graph.number_of_edges(),
        "edges_by_kind": dict(Counter(d["kind"] for _, _, d in graph.edges(data=True))),
        "qdrant_collection": COLLECTION, "qdrant_points": n_indexed, "embedding_model": EMBED_MODEL,
    }
    (WORKDIR / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
