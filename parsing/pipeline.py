"""Run the right parser for every file in a repository manifest and persist the results.

Output: data/repos/<repo_id>/parsed.jsonl  (one ParsedFile per line)  +  status PARSING -> PARSED.
A parser that crashes never aborts the run: that file is recorded with an error (and indexed as plain text
when it is a text file).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Callable, Iterator

from ..repository import RepositoryManager, State
from ..repository.models import Category, FileRecord
from . import api_spec, code, docs, image, logs, pdf, sql, test_report
from .common import parse_plain, read_text
from .models import ParsedFile

PARSERS: dict[Category, Callable[[Path, str, FileRecord], ParsedFile]] = {
    Category.SOURCE_CODE: code.parse,
    Category.DOC_CONFIG: docs.parse,
    Category.PDF: pdf.parse,
    Category.IMAGE: image.parse,
    Category.API_SPEC: api_spec.parse,
    Category.SQL: sql.parse,
    Category.LOG: logs.parse,
    Category.TEST_REPORT: test_report.parse,
}
_BINARY = {Category.PDF, Category.IMAGE}


def parse_file(path: Path, rec: FileRecord) -> ParsedFile:
    try:
        return PARSERS[rec.category](path, rec.path, rec)
    except Exception as exc:  # untrusted input: never let one file stop the run
        err = f"{type(exc).__name__}: {str(exc)[:200]}"
        if rec.category in _BINARY:
            return ParsedFile(rec.path, rec.category, "failed", error=err)
        return parse_plain(rec.path, read_text(path), rec.category, "text", "text_fallback", error=err)


def parse_repository(manager: RepositoryManager, repo_id: str) -> dict:
    manifest = manager.get_manifest(repo_id)
    src = manager.source_dir(repo_id).resolve()
    manager.set_status(repo_id, State.PARSING, f"Parsing {len(manifest.files)} files.")
    parsed: list[ParsedFile] = []
    for rec in manifest.files:
        path = (src / rec.path).resolve()
        if src not in path.parents:     # manifest paths are ours, but never trust a path blindly
            continue
        parsed.append(parse_file(path, rec))

    for pf in parsed:
        for n, c in enumerate(pf.chunks):
            c.id = f"{pf.path}::{n}"

    out = manager.repo_dir(repo_id) / "parsed.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for pf in parsed:
            fh.write(json.dumps(pf.to_dict(), ensure_ascii=False) + "\n")
    os.replace(tmp, out)

    failures = [f"{pf.path}: {pf.error}" for pf in parsed if pf.error]
    summary = {
        "files": len(parsed), "files_with_errors": len(failures),
        "chunks": sum(len(pf.chunks) for pf in parsed),
        "chunks_by_kind": dict(Counter(c.kind for pf in parsed for c in pf.chunks)),
        "symbols": sum(len(pf.symbols) for pf in parsed),
        "refs_by_kind": dict(Counter(r.kind for pf in parsed for r in pf.refs)),
        "parsers": dict(Counter(pf.parser for pf in parsed)),
    }
    prev = manager.get_status(repo_id)
    manager.set_status(repo_id, State.PARSED, f"{summary['chunks']} chunks from {len(parsed)} files.",
                       warnings=prev.warnings + failures[:20],
                       summary={**prev.summary, "parsing": summary})
    return summary


def load_parsed(manager: RepositoryManager, repo_id: str) -> Iterator[ParsedFile]:
    path = manager.repo_dir(repo_id) / "parsed.jsonl"
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield ParsedFile.from_dict(json.loads(line))
