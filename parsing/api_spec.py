"""OpenAPI / Swagger parser: one chunk per operation and per schema, with line ranges into the spec file."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import yaml

from ..repository.models import Category, FileRecord
from .common import MAX_CHUNK_CHARS, parse_plain, read_text, split_lines
from .models import Chunk, ParsedFile, Ref, Symbol

_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


def _refs_in(obj: Any) -> Iterator[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "$ref" and isinstance(v, str):
                yield v.rsplit("/", 1)[-1]
            else:
                yield from _refs_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _refs_in(v)


def _label(schema: Any) -> str:
    if not isinstance(schema, dict):
        return "any"
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if schema.get("type") == "array":
        return f"array<{_label(schema.get('items'))}>"
    return str(schema.get("type") or ("object" if "properties" in schema else "any"))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _find_key(lines: list[str], key: str, after: int = 0) -> int:
    rx = re.compile(r"""^\s*["']?%s["']?\s*:""" % re.escape(key))
    for i in range(after, len(lines)):
        if rx.match(lines[i]):
            return i + 1
    return 0


def _block_end(lines: list[str], start: int) -> int:
    base = _indent(lines[start - 1])
    last = start
    for j in range(start + 1, len(lines) + 1):
        ln = lines[j - 1]
        if not ln.strip():
            continue
        ind = _indent(ln)
        if ind < base or (ind == base and not ln.lstrip().startswith(("}", "]"))):
            return last
        last = j
        if ind == base:        # closing brace of a JSON object at the same indent
            return j
    return last


def _render_operation(method: str, path: str, op: dict, shared_params: list) -> str:
    out = [f"{method.upper()} {path}"]
    if op.get("summary"):
        out.append(f"summary: {op['summary']}")
    if op.get("description"):
        out.append(f"description: {str(op['description'])[:500]}")
    if op.get("operationId"):
        out.append(f"operationId: {op['operationId']}")
    if op.get("tags"):
        out.append(f"tags: {', '.join(map(str, op['tags']))}")
    params = [p for p in (shared_params + (op.get("parameters") or [])) if isinstance(p, dict)]
    if params:
        out.append("parameters: " + "; ".join(
            f"{p.get('name', p.get('$ref', '?'))} ({p.get('in', '?')}{', required' if p.get('required') else ''}, "
            f"{_label(p.get('schema', p))})" for p in params))
    body = op.get("requestBody")
    if isinstance(body, dict):
        content = body.get("content") or {}
        out.append("requestBody: " + "; ".join(f"{ct} -> {_label(v.get('schema'))}" for ct, v in content.items()
                                               if isinstance(v, dict)) if content else "requestBody")
    resp = op.get("responses") or {}
    if isinstance(resp, dict):
        parts = []
        for code, r in resp.items():
            r = r if isinstance(r, dict) else {}
            content = r.get("content") or {}
            schema = next((_label(v.get("schema")) for v in content.values() if isinstance(v, dict)), "") \
                or (_label(r["schema"]) if "schema" in r else "")
            parts.append(f"{code}: {r.get('description', '')}" + (f" -> {schema}" if schema else ""))
        if parts:
            out.append("responses: " + "; ".join(parts))
    if op.get("security"):
        out.append(f"security: {json.dumps(op['security'])[:200]}")
    return "\n".join(out)[: MAX_CHUNK_CHARS * 2]


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    text = read_text(path)
    lines = split_lines(text)
    try:
        doc = json.loads(text) if rel.lower().endswith(".json") else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError) as exc:
        return parse_plain(rel, text, Category.API_SPEC, "api_spec_text", error=f"Could not parse spec: {exc}"[:300])
    if not isinstance(doc, dict) or not ("openapi" in doc or "swagger" in doc):
        return parse_plain(rel, text, Category.API_SPEC, "api_spec_text", error="Not an OpenAPI/Swagger document.")

    pf = ParsedFile(rel, Category.API_SPEC, "openapi",
                    meta={"version": str(doc.get("openapi") or doc.get("swagger")),
                          "title": (doc.get("info") or {}).get("title", "")})
    info = doc.get("info") or {}
    servers = [s.get("url") for s in doc.get("servers") or [] if isinstance(s, dict)]
    pf.chunks.append(Chunk(rel, "api_info", "\n".join(filter(None, [
        f"API: {info.get('title', '')} {info.get('version', '')}", str(info.get("description", ""))[:800],
        f"servers: {', '.join(map(str, servers))}" if servers else ""])), 1, min(len(lines), 30), title="API info"))

    paths = doc.get("paths") if isinstance(doc.get("paths"), dict) else {}
    for p, item in paths.items():
        if not isinstance(item, dict):
            continue
        p_line = _find_key(lines, p)
        shared = item.get("parameters") if isinstance(item.get("parameters"), list) else []
        for method in _METHODS:
            op = item.get(method)
            if not isinstance(op, dict):
                continue
            m_line = _find_key(lines, method, p_line) if p_line else 0
            s = m_line or 1
            e = _block_end(lines, s) if m_line else len(lines)
            name = f"{method.upper()} {p}"
            pf.chunks.append(Chunk(rel, "api_endpoint", _render_operation(method, p, op, shared), s, e, title=name,
                                   meta={"operationId": op.get("operationId"), "method": method.upper(), "path": p}))
            pf.symbols.append(Symbol(name, name, "endpoint", rel, s, e, name, str(op.get("summary") or ""),
                                     {"operationId": op.get("operationId"), "tags": op.get("tags") or []}))
            for ref in dict.fromkeys(_refs_in(op)):
                pf.refs.append(Ref("schema_ref", ref, rel, s, {"from": name}))

    comp = doc.get("components") if isinstance(doc.get("components"), dict) else {}
    schemas = comp.get("schemas") or doc.get("definitions") or {}
    anchor = _find_key(lines, "schemas") or _find_key(lines, "definitions")
    for name, sch in (schemas.items() if isinstance(schemas, dict) else []):
        if not isinstance(sch, dict):
            continue
        s = _find_key(lines, name, anchor) if anchor else 0
        e = _block_end(lines, s) if s else len(lines)
        props = sch.get("properties") or {}
        req = set(sch.get("required") or [])
        desc = [f"Schema {name}: {sch.get('type', 'object')}"]
        if sch.get("description"):
            desc.append(str(sch["description"])[:400])
        if isinstance(props, dict) and props:
            desc.append("properties: " + "; ".join(
                f"{k} ({_label(v)}{', required' if k in req else ''})" for k, v in props.items()))
        pf.chunks.append(Chunk(rel, "api_schema", "\n".join(desc)[: MAX_CHUNK_CHARS * 2], s or 1, e, title=name))
        pf.symbols.append(Symbol(name, name, "schema", rel, s or 1, e, f"schema {name}",
                                 meta={"properties": list(props) if isinstance(props, dict) else []}))
        for ref in dict.fromkeys(_refs_in(sch)):
            pf.refs.append(Ref("schema_ref", ref, rel, s or 1, {"from": name}))
    return pf
