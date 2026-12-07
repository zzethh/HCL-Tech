"""Log parser: groups lines into events, keeps each error/warning event whole, extracts stack frames."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..repository.models import Category, FileRecord
from .common import MAX_CHUNK_CHARS, read_text, split_lines
from .models import Chunk, ParsedFile, Ref

_LEVEL = re.compile(r"\b(TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|ERROR|CRITICAL|FATAL|SEVERE)\b")
_TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_EXC = re.compile(r"^\s*((?:[A-Za-z_][\w]*\.)*[A-Za-z_]\w*(?:Error|Exception|Failure|Panic))\b:?\s*(.*)$")
_PY_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_JAVA_FRAME = re.compile(r"\bat\s+([\w.$<>]+)\(([\w$]+\.\w+):(\d+)\)")
_JS_FRAME = re.compile(r"\bat\s+(?:([\w.$<>]+)\s+\()?([^\s()]+\.(?:js|ts|jsx|tsx|mjs)):(\d+)(?::\d+)?\)?")
_CONT = re.compile(r"^(\s+|Traceback \(most recent call last\)|Caused by:|\.\.\. \d+ more)")
_SEVERE = {"WARN", "WARNING", "ERROR", "CRITICAL", "FATAL", "SEVERE"}
MAX_EVENT_CHUNKS = 300


def frames_in(text: str) -> list[tuple[str, int, str]]:
    """[(path_or_filename, line_no, function)] for Python / Java / JS stack frames in `text`."""
    out = []
    for ln in text.split("\n"):
        if (m := _PY_FRAME.search(ln)):
            out.append((m.group(1), int(m.group(2)), m.group(3)))
        elif (m := _JAVA_FRAME.search(ln)):
            out.append((m.group(2), int(m.group(3)), m.group(1)))
        elif (m := _JS_FRAME.search(ln)):
            out.append((m.group(2), int(m.group(3)), m.group(1) or ""))
    return out


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    lines = split_lines(read_text(path))
    pf = ParsedFile(rel, Category.LOG, "log_events")
    # 1. group lines into events: a new event starts at a line that is not a continuation
    events: list[tuple[int, int]] = []
    for i, ln in enumerate(lines, 1):
        if events and (_CONT.match(ln) or not ln.strip()):
            events[-1] = (events[-1][0], i)
        elif events and not _LEVEL.search(ln) and not _TS.search(ln) and _EXC.match(ln):
            events[-1] = (events[-1][0], i)          # bare "ValueError: ..." line belongs to the event above
        else:
            events.append((i, i))

    levels: Counter = Counter()
    signatures: Counter = Counter()
    stamps: list[str] = []
    chunks: list[Chunk] = []
    window: list[tuple[int, int]] = []

    def flush_window() -> None:
        if window:
            s, e = window[0][0], window[-1][1]
            chunks.append(Chunk(rel, "log_window", "\n".join(lines[s - 1:e])[: MAX_CHUNK_CHARS * 2], s, e, title=rel))
            window.clear()

    severe_count = 0
    for s, e in events:
        text = "\n".join(lines[s - 1:e])
        lm = _LEVEL.search(lines[s - 1])
        level = (lm.group(1) if lm else "").replace("WARNING", "WARN")
        if level:
            levels[level] += 1
        if (tm := _TS.search(lines[s - 1])):
            stamps.append(tm.group(0))
        exc = next((m for m in (_EXC.match(x) for x in reversed(lines[s - 1:e])) if m), None)
        is_severe = level in _SEVERE or "Traceback (most recent call last)" in text or exc is not None
        if is_severe:
            flush_window()
            severe_count += 1
            sig = (exc.group(1) if exc else level) + ": " + re.sub(r"\d+", "N", (exc.group(2) if exc else lines[s - 1])[:100])
            signatures[sig] += 1
            if len(chunks) < MAX_EVENT_CHUNKS:
                chunks.append(Chunk(rel, "log_error", text[: MAX_CHUNK_CHARS * 2], s, e, title=sig[:120],
                                    meta={"level": level or "ERROR", "exception": exc.group(1) if exc else None,
                                          "timestamp": tm.group(0) if (tm := _TS.search(lines[s - 1])) else None}))
            for fpath, ln_no, fn in frames_in(text):
                pf.refs.append(Ref("stack_frame", fpath, rel, s, {"line_no": ln_no, "function": fn,
                                                                  "exception": exc.group(1) if exc else None}))
        else:
            window.append((s, e))
            if sum(x[1] - x[0] + 1 for x in window) > 40:
                flush_window()
    flush_window()
    if len(chunks) > MAX_EVENT_CHUNKS * 2:
        del chunks[MAX_EVENT_CHUNKS * 2:]
        pf.meta["truncated"] = True

    summary = [f"Log file {rel}: {len(lines)} lines, {len(events)} events.",
               "levels: " + ", ".join(f"{k}={v}" for k, v in levels.most_common()) if levels else "",
               f"time range: {stamps[0]} .. {stamps[-1]}" if stamps else "",
               "top error signatures: " + "; ".join(f"{k} x{v}" for k, v in signatures.most_common(8)) if signatures else ""]
    pf.chunks.append(Chunk(rel, "log_summary", "\n".join(x for x in summary if x), 1, max(1, len(lines)), title=f"{rel} summary",
                           meta={"levels": dict(levels), "severe_events": severe_count}))
    pf.chunks.extend(chunks)
    pf.meta.update({"events": len(events), "levels": dict(levels)})
    return pf
