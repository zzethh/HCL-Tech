"""SQL parser: statement splitting (quotes, comments, $$ bodies), CREATE TABLE columns / keys, foreign keys."""
from __future__ import annotations

import re
from pathlib import Path

from ..repository.models import Category, FileRecord
from .common import MAX_CHUNK_CHARS, read_text
from .models import Chunk, ParsedFile, Ref, Symbol

_CREATE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:GLOBAL\s+|LOCAL\s+)?(?:TEMP(?:ORARY)?\s+)|UNIQUE\s+|MATERIALIZED\s+)*"
    r"(TABLE|INDEX|VIEW|FUNCTION|PROCEDURE|TRIGGER|TYPE|SEQUENCE|SCHEMA|EXTENSION)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([\w.\"`\[\]]+)", re.I)
_ALTER_TABLE = re.compile(r"^\s*ALTER\s+TABLE\s+(?:ONLY\s+)?(?:IF\s+EXISTS\s+)?([\w.\"`\[\]]+)", re.I)
_FK = re.compile(r"FOREIGN\s+KEY\s*\(([^)]*)\)\s*REFERENCES\s+([\w.\"`\[\]]+)\s*(?:\(([^)]*)\))?", re.I)
_INLINE_REF = re.compile(r"\bREFERENCES\s+([\w.\"`\[\]]+)\s*(?:\(([^)]*)\))?", re.I)
_PK = re.compile(r"PRIMARY\s+KEY\s*\(([^)]*)\)", re.I)
_COLUMN = re.compile(
    r"^(\S+)\s+([A-Za-z_][\w ]*?(?:\([^)]*\))?)(?=\s+(?:NOT|NULL|DEFAULT|PRIMARY|REFERENCES|UNIQUE|CHECK|"
    r"AUTO_INCREMENT|AUTOINCREMENT|GENERATED|COLLATE|CONSTRAINT|COMMENT)\b|\s*$)", re.I)
_TABLE_LEVEL = re.compile(r"^(?:CONSTRAINT\s+\S+\s+)?(?:PRIMARY|FOREIGN|UNIQUE|CHECK|INDEX|KEY|FULLTEXT|EXCLUDE)\b", re.I)
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)


def split_statements(text: str) -> list[tuple[int, int, str]]:
    """[(start_line, end_line, text)] honouring '...' strings, comments and $tag$ ... $tag$ bodies."""
    out: list[tuple[int, int, str]] = []
    cur: list[str] = []
    line, start, i, n = 1, None, 0, len(text)
    in_str = in_block = False
    dollar = None

    def emit(end_line: int) -> None:
        nonlocal cur, start
        stmt = "".join(cur).strip()
        if stmt and start is not None:
            out.append((start, end_line, stmt))
        cur, start = [], None

    while i < n:
        c, two = text[i], text[i:i + 2]
        if in_block:
            if two == "*/":
                cur.append("*/"); i += 2; in_block = False; continue
        elif in_str:
            if c == "'":
                if text[i + 1:i + 2] == "'":
                    cur.append("''"); i += 2; continue
                in_str = False
        elif dollar:
            if text.startswith(dollar, i):
                cur.append(dollar); i += len(dollar); dollar = None; continue
        else:
            if two == "--":
                j = text.find("\n", i)
                j = n if j == -1 else j
                cur.append(text[i:j]); i = j; continue
            if two == "/*":
                in_block = True; cur.append("/*"); i += 2; continue
            if c == "'":
                in_str = True
                start = line if start is None else start
            elif c == "$":
                m = re.match(r"\$\w*\$", text[i:i + 64])
                if m:
                    dollar = m.group()
                    start = line if start is None else start
                    cur.append(dollar); i += len(dollar); continue
            elif c == ";":
                cur.append(";"); emit(line); i += 1; continue
            elif start is None and not c.isspace():
                start = line
        if c == "\n":
            line += 1
        cur.append(c)
        i += 1
    emit(line)
    return out


def _name(raw: str) -> str:
    return re.sub(r'[`"\[\]]', "", raw).lower()


def _cols(raw: str) -> list[str]:
    return [_name(c.strip()) for c in raw.split(",") if c.strip()]


def _split_top_level(body: str) -> list[str]:
    parts, depth, cur, quote = [], 0, [], None
    for ch in body:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip()); cur = []; continue
        cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _table_body(stmt: str) -> str:
    code = _COMMENT.sub(" ", stmt)
    a = code.find("(")
    if a == -1:
        return ""
    depth = 0
    for j in range(a, len(code)):
        depth += code[j] == "("
        depth -= code[j] == ")"
        if depth == 0:
            return code[a + 1:j]
    return code[a + 1:]


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    pf = ParsedFile(rel, Category.SQL, "sql_statements")
    script: list[tuple[int, int, str]] = []

    def flush() -> None:
        if script:
            pf.chunks.append(Chunk(rel, "sql_script", "\n\n".join(t for _, _, t in script)[:MAX_CHUNK_CHARS * 2],
                                   script[0][0], script[-1][1], title=rel))
            script.clear()

    for s, e, stmt in split_statements(read_text(path)):
        code = _COMMENT.sub(" ", stmt)
        m = _CREATE.match(code)
        alt = _ALTER_TABLE.match(code)
        if m and m.group(1).upper() == "TABLE":
            flush()
            full = _name(m.group(2))
            cols, pk, fks = [], [], []
            for part in _split_top_level(_table_body(stmt)):
                if _TABLE_LEVEL.match(part):
                    if (pm := _PK.search(part)):
                        pk += _cols(pm.group(1))
                    if (fm := _FK.search(part)):
                        fks.append((_cols(fm.group(1)), _name(fm.group(2)), _cols(fm.group(3) or "")))
                    continue
                cm = _COLUMN.match(part)
                if not cm:
                    continue
                col = {"name": _name(cm.group(1)), "type": cm.group(2).strip()}
                cols.append(col)
                if re.search(r"PRIMARY\s+KEY", part, re.I):
                    pk.append(col["name"])
                if (im := _INLINE_REF.search(part)):
                    fks.append(([col["name"]], _name(im.group(1)), _cols(im.group(2) or "")))
            pf.symbols.append(Symbol(full.split(".")[-1], full, "table", rel, s, e,
                                     f"CREATE TABLE {full}", meta={"columns": cols, "primary_key": pk}))
            pf.chunks.append(Chunk(rel, "sql_table", stmt[:MAX_CHUNK_CHARS * 2], s, e, title=full,
                                   meta={"columns": [c["name"] for c in cols]}))
            for cols_, ref_t, ref_c in fks:
                pf.refs.append(Ref("foreign_key", ref_t, rel, s, {"from_table": full, "columns": cols_,
                                                                  "ref_columns": ref_c}))
        elif m:
            flush()
            kind, full = m.group(1).lower(), _name(m.group(2))
            pf.symbols.append(Symbol(full.split(".")[-1], full, kind, rel, s, e, f"CREATE {kind.upper()} {full}"))
            pf.chunks.append(Chunk(rel, "sql_statement", stmt[:MAX_CHUNK_CHARS * 2], s, e, title=f"{kind} {full}"))
            if kind == "index" and (on := re.search(r"\bON\s+(?:ONLY\s+)?([\w.\"`\[\]]+)", code, re.I)):
                pf.refs.append(Ref("index_on", _name(on.group(1)), rel, s, {"index": full}))
        elif alt:
            flush()
            tbl = _name(alt.group(1))
            pf.chunks.append(Chunk(rel, "sql_statement", stmt[:MAX_CHUNK_CHARS * 2], s, e, title=f"alter {tbl}"))
            for fm in _FK.finditer(code):
                pf.refs.append(Ref("foreign_key", _name(fm.group(2)), rel, s,
                                   {"from_table": tbl, "columns": _cols(fm.group(1)),
                                    "ref_columns": _cols(fm.group(3) or "")}))
        else:
            if sum(len(t) for _, _, t in script) + len(stmt) > MAX_CHUNK_CHARS:
                flush()
            script.append((s, e, stmt))
    flush()
    return pf
