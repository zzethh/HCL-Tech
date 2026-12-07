"""Test-report parser: JUnit XML (summary, per-suite, one chunk per failure) and a text fallback for HTML/JSON."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

from defusedxml import ElementTree as SafeET
from defusedxml.common import DefusedXmlException

from ..repository.models import Category, FileRecord
from .common import MAX_CHUNK_CHARS, parse_plain, read_text, split_lines
from .logs import frames_in
from .models import Chunk, ParsedFile, Ref, Symbol


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        self._skip += tag in {"script", "style"}

    def handle_endtag(self, tag):
        self._skip -= tag in {"script", "style"} and self._skip > 0
        if tag in {"tr", "p", "div", "li", "br", "h1", "h2", "h3", "table"}:
            self.out.append("\n")

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.out.append(data.strip() + " ")


def _junit(rel: str, text: str) -> ParsedFile:
    root = SafeET.fromstring(text.encode("utf-8", errors="replace"))
    lines = split_lines(text)
    case_lines = [i for i, ln in enumerate(lines, 1) if "<testcase" in ln]
    pf = ParsedFile(rel, Category.TEST_REPORT, "junit_xml")
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    idx = 0
    for suite in suites:
        cases = suite.findall("testcase")
        counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
        names = []
        for case in cases:
            s = case_lines[idx] if idx < len(case_lines) else 1
            idx += 1
            name, cls = case.get("name", "?"), case.get("classname", "")
            fail = case.find("failure")
            err = case.find("error")
            skip = case.find("skipped")
            node = fail if fail is not None else err
            status = "failed" if fail is not None else "error" if err is not None else "skipped" if skip is not None else "passed"
            counts[status] += 1
            names.append(f"{'PASS' if status == 'passed' else status.upper()} {cls}.{name}".strip("."))
            if node is not None:
                body = ((node.get("message") or "") + "\n" + (node.text or "")).strip()
                qn = f"{cls}.{name}".strip(".")
                pf.chunks.append(Chunk(rel, "test_failure", f"{status.upper()}: {qn}\n{body}"[: MAX_CHUNK_CHARS * 2], s,
                                       s, title=qn, meta={"status": status, "classname": cls, "test": name,
                                                          "suite": suite.get("name")}))
                pf.symbols.append(Symbol(name, qn, "test_case", rel, s, s, meta={"status": status, "classname": cls}))
                pf.refs.append(Ref("test_ref", qn, rel, s, {"classname": cls, "test": name}))
                for fpath, ln_no, fn in frames_in(body):
                    pf.refs.append(Ref("stack_frame", fpath, rel, s, {"line_no": ln_no, "function": fn}))
        totals["tests"] += len(cases)
        totals["failures"] += counts["failed"]
        totals["errors"] += counts["error"]
        totals["skipped"] += counts["skipped"]
        pf.chunks.append(Chunk(rel, "test_suite", f"Suite {suite.get('name', '?')}: {len(cases)} tests, "
                               f"{counts['passed']} passed, {counts['failed']} failed, {counts['error']} errors, "
                               f"{counts['skipped']} skipped.\n" + "\n".join(names[:200]), None, None,
                               title=str(suite.get("name", "suite")), meta=counts))
    pf.chunks.insert(0, Chunk(rel, "test_summary", f"Test report {rel}: {totals['tests']} tests, "
                              f"{totals['failures']} failures, {totals['errors']} errors, {totals['skipped']} skipped.",
                              1, max(1, len(lines)), title=f"{rel} summary", meta=totals))
    pf.meta.update(totals)
    return pf


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    text = read_text(path)
    low = rel.lower()
    if low.endswith(".xml"):
        try:
            return _junit(rel, text)
        except (SafeET.ParseError, DefusedXmlException, ValueError) as exc:
            return parse_plain(rel, text, Category.TEST_REPORT, "test_report_text", "text_windows",
                               error=f"Could not parse XML report: {str(exc)[:200]}")
    if low.endswith((".html", ".htm")):
        h = _Text()
        h.feed(text)
        flat = "".join(h.out)
        pf = parse_plain(rel, flat, Category.TEST_REPORT, "test_report_text", "html_text")
        for c in pf.chunks:
            c.start_line = c.end_line = None   # line numbers of stripped text don't map to the HTML file
        return pf
    try:
        json.loads(text)
    except ValueError:
        pass
    return parse_plain(rel, text, Category.TEST_REPORT, "test_report_text", "json_windows")
