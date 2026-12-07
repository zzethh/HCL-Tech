"""Documentation and configuration parser: Markdown / reST by section, everything else by line windows.

Markdown and reST also yield `image` and `link` refs (with alt text and the heading they sit under), which is
how diagrams in a README get tied to the code that the surrounding text describes.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path, PurePosixPath

from ..repository.models import Category, FileRecord
from .common import add_range_chunks, parse_plain, read_text, resolve_repo_path, split_lines
from .models import ParsedFile, Ref

_ATX = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_MD_IMG = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_HTML_IMG = re.compile(r"<img\b[^>]*?\bsrc=[\"']([^\"']+)[\"'][^>]*>", re.I)
_HTML_ALT = re.compile(r"\balt=[\"']([^\"']*)[\"']", re.I)
_MD_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(\s*<?([^)\s>]+)>?[^)]*\)")
_IMG_MACRO = re.compile(r"\{\{\s*image\((.*?)\)\s*\}\}")   # MkDocs macros: {{ image("a/b.png", "caption", base="x") }}
_RST_UNDERLINE = re.compile(r"^([=\-~^\"#*+`:.'_])\1{2,}\s*$")
_RST_IMG = re.compile(r"^\s*\.\.\s+(?:image|figure)::\s*(\S+)")
_CONFIG_EXTS = {".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".json"}
_CONFIG_NAMES = {"Dockerfile", "Makefile", "Procfile", "Pipfile", "CODEOWNERS"}


def _add_ref(pf: ParsedFile, kind: str, raw: str, line: int, heading: str, alt: str = "") -> None:
    resolved = resolve_repo_path(pf.path, raw)
    if resolved is None:
        if kind == "image":   # remote image: keep it, flagged, so nothing silently disappears
            pf.refs.append(Ref("image", raw, pf.path, line, {"alt": alt, "heading": heading, "external": True}))
        return
    pf.refs.append(Ref(kind, resolved, pf.path, line, {"alt": alt, "heading": heading}))


def _macro_image(args: str):
    """(path, caption) from the arguments of an `image(...)` macro call, or None if they are not plain literals."""
    try:
        call = ast.parse(f"image({args})", mode="eval").body
        lit = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        kw = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
    except (SyntaxError, ValueError):
        return None
    source = lit[0] if lit else kw.get("source")
    if not isinstance(source, str):
        return None
    caption = (lit[1] if len(lit) > 1 else "") or kw.get("title") or kw.get("alt") or ""
    base = kw.get("base") or ""
    return (f"{base}/{source}" if base else source), str(caption)


def _sections(lines: list[str], rst: bool) -> list[tuple[int, str, int]]:
    """Return [(level, title, start_line)] headings, ignoring fenced code (markdown)."""
    out: list[tuple[int, str, int]] = []
    in_fence = False
    levels: dict[str, int] = {}
    for i, ln in enumerate(lines, 1):
        if not rst:
            if _FENCE.match(ln):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = _ATX.match(ln)
            if m:
                out.append((len(m.group(1)), m.group(2).strip(), i))
                continue
            if i >= 2 and lines[i - 2].strip() and re.match(r"^(=+|-+)\s*$", ln) and not _ATX.match(lines[i - 2]) \
                    and not lines[i - 2].lstrip().startswith(("-", "*", "+", ">", "|")):
                if not out or out[-1][2] != i - 1:
                    out.append((1 if ln.startswith("=") else 2, lines[i - 2].strip(), i - 1))
        else:
            if i >= 2 and lines[i - 2].strip() and _RST_UNDERLINE.match(ln) and len(ln.strip()) >= len(lines[i - 2].strip()):
                ch = ln[0]
                levels.setdefault(ch, len(levels) + 1)
                out.append((levels[ch], lines[i - 2].strip(), i - 1))
    return out


def parse_markup(rel: str, text: str, rst: bool = False) -> ParsedFile:
    lines = split_lines(text)
    pf = ParsedFile(rel, Category.DOC_CONFIG, "rst_sections" if rst else "markdown_sections")
    if not lines:
        return pf
    heads = _sections(lines, rst)
    # section boundaries: preamble (title = file name) + one section per heading
    bounds = [(0, PurePosixPath(rel).name, 1)] if (not heads or heads[0][2] > 1) else []
    bounds += heads
    stack: list[tuple[int, str]] = []
    section_of_line: dict[int, str] = {}
    for idx, (level, title, start) in enumerate(bounds):
        end = (bounds[idx + 1][2] - 1) if idx + 1 < len(bounds) else len(lines)
        if level:
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        path = " > ".join(t for _, t in stack) if level else title
        body = [ln for ln in lines[start - 1:end] if ln.strip()]
        for ln_no in range(start, end + 1):
            section_of_line[ln_no] = path
        if len(body) > 1 or (len(body) == 1 and not level) or (len(bounds) == 1 and body):
            add_range_chunks(pf, lines, start, end, "doc_section", title=path, level=level)

    in_fence = False
    for i, ln in enumerate(lines, 1):
        heading = section_of_line.get(i, "")
        if not rst:
            if _FENCE.match(ln):
                in_fence = not in_fence
            if in_fence:
                continue
            for m in _MD_IMG.finditer(ln):
                _add_ref(pf, "image", m.group(2), i, heading, m.group(1))
            for m in _HTML_IMG.finditer(ln):
                alt = _HTML_ALT.search(m.group(0))
                _add_ref(pf, "image", m.group(1), i, heading, alt.group(1) if alt else "")
            for m in _MD_LINK.finditer(ln):
                _add_ref(pf, "link", m.group(2), i, heading, m.group(1))
            for m in _IMG_MACRO.finditer(ln):
                if (parsed := _macro_image(m.group(1))):
                    # the macro's root folder is a site setting, not a path relative to this file:
                    # keep the raw path and let the normalizer resolve it by suffix
                    pf.refs.append(Ref("image", parsed[0], pf.path, i,
                                       {"alt": parsed[1], "heading": heading, "macro": True}))
        else:
            m = _RST_IMG.match(ln)
            if m:
                alt = ""
                for nxt in lines[i:i + 4]:
                    am = re.match(r"^\s*:alt:\s*(.*)$", nxt)
                    if am:
                        alt = am.group(1)
                _add_ref(pf, "image", m.group(1), i, heading, alt)
    return pf


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    text = read_text(path)
    p = PurePosixPath(rel)
    ext = p.suffix.lower()
    if ext in {".md", ".markdown"}:
        return parse_markup(rel, text)
    if ext == ".rst":
        return parse_markup(rel, text, rst=True)
    is_config = ext in _CONFIG_EXTS or p.name in _CONFIG_NAMES
    return parse_plain(rel, text, Category.DOC_CONFIG, "config" if is_config else "text",
                       parser="config_windows" if is_config else "text_windows")
