"""Source-code parser. Python uses the real `ast`; other languages use per-language regexes + brace matching.

Output per file: one chunk per function / method, one per class header, and "module_code" chunks for the
remaining top-level lines; symbols with exact line ranges; import and call refs.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from ..repository.models import Category, FileRecord
from .common import add_range_chunks, merge_ranges, parse_plain, read_text, split_lines
from .models import ParsedFile, Ref, Symbol

# ---------------------------------------------------------------------------------------------- Python

def _dotted(node: ast.AST):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _receiver_types(fn) -> dict[str, str]:
    """Best-effort local typing: `x = Cls(...)`, `self.x = Cls(...)`, `x: Cls`, and annotated parameters."""
    types: dict[str, str] = {}
    for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
        if a.annotation is not None and (t := _dotted(a.annotation)):
            types[a.arg] = t
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call) and (t := _dotted(sub.value.func)):
            for tgt in sub.targets:
                if (name := _dotted(tgt)):
                    types[name] = t
        elif isinstance(sub, ast.AnnAssign) and (name := _dotted(sub.target)) and (t := _dotted(sub.annotation)):
            types[name] = t
    return types


def _resolve_relative(rel: str, level: int, module: str) -> str:
    pkg = rel.split("/")[:-1]
    base = pkg[: max(0, len(pkg) - (level - 1))]
    return ".".join(base + ([module] if module else []))


def _signature(node) -> str:
    sig = f"{'async ' if isinstance(node, ast.AsyncFunctionDef) else ''}def {node.name}({ast.unparse(node.args)})"
    return sig + (f" -> {ast.unparse(node.returns)}" if node.returns else "")


def parse_python(rel: str, text: str) -> ParsedFile:
    tree = ast.parse(text)
    lines = split_lines(text)
    pf = ParsedFile(rel, Category.SOURCE_CODE, "python_ast")
    covered: list[tuple[int, int]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                pf.refs.append(Ref("import", a.name, rel, node.lineno, {"alias": a.asname}))
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_relative(rel, node.level, node.module or "") if node.level else (node.module or "")
            pf.refs.append(Ref("import", target, rel, node.lineno,
                               {"names": [a.name for a in node.names], "relative": bool(node.level),
                                "asnames": {a.name: a.asname for a in node.names if a.asname}}))

    def start_of(n) -> int:
        return min([d.lineno for d in n.decorator_list] + [n.lineno])

    def visit(body, scope: list[str]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = ".".join(scope + [node.name])
                s, e = start_of(node), node.end_lineno
                kind = "method" if scope and scope_is_class[-1] else "function"
                decorators = [ast.unparse(d) for d in node.decorator_list]
                pf.symbols.append(Symbol(node.name, qn, kind, rel, s, e, _signature(node),
                                         (ast.get_docstring(node) or "")[:500], {"decorators": decorators}))
                add_range_chunks(pf, lines, s, e, kind, title=qn, symbol=qn)
                covered.append((s, e))
                types = _receiver_types(node)
                seen: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        name = _dotted(sub.func)
                        if name and name not in seen and len(seen) < 200:
                            seen.add(name)
                            meta = {"caller": qn}
                            recv = types.get(name.rsplit(".", 1)[0]) if "." in name else None
                            if recv:
                                meta["receiver_type"] = recv
                            pf.refs.append(Ref("call", name, rel, sub.lineno, meta))
            elif isinstance(node, ast.ClassDef):
                qn = ".".join(scope + [node.name])
                s, e = start_of(node), node.end_lineno
                children = [c for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
                header_end = (start_of(children[0]) - 1) if children else e
                bases = [b for b in (_dotted(x) for x in node.bases) if b]
                pf.symbols.append(Symbol(node.name, qn, "class", rel, s, e, f"class {node.name}({', '.join(bases)})",
                                         (ast.get_docstring(node) or "")[:500],
                                         {"bases": bases, "decorators": [ast.unparse(d) for d in node.decorator_list]}))
                for b in bases:
                    pf.refs.append(Ref("inherits", b, rel, node.lineno, {"class": qn}))
                if header_end >= s:
                    add_range_chunks(pf, lines, s, header_end, "class", title=qn, symbol=qn)
                covered.append((s, e))
                scope_is_class.append(True)
                visit(node.body, scope + [node.name])
                scope_is_class.pop()

    scope_is_class: list[bool] = [False]
    visit(tree.body, [])
    # class bodies are covered by their own chunks; everything else at top level is "module code"
    top = [(n.lineno, n.end_lineno) for n in tree.body
           if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for s, e in merge_ranges(top, gap=1):
        add_range_chunks(pf, lines, s, e, "module_code", title=rel)
    return pf


# ---------------------------------------------------------------------------------------- other languages

_KEYWORDS = frozenset("""if for while switch catch return function else do new sizeof typeof await throw elif match
case defer go using lock foreach when with assert print println synchronized try finally yield super this self
else""".split())

_JAVA_MOD = r"(?:(?:public|private|protected|static|final|abstract|synchronized|native|default|override|virtual|internal|async|sealed|partial)\s+)"
_C_STYLE_TYPE = rf"^\s*{_JAVA_MOD}*(?:class|interface|enum|record|struct)\s+(\w+)"
_C_STYLE_METHOD = rf"^\s*{_JAVA_MOD}+[\w<>\[\],.?\s]+?\s+(\w+)\s*\([^;{{]*\)?\s*(?:throws\s+[\w,.\s]+)?\{{?\s*$"

LANGS: dict[str, dict] = {
    "javascript": dict(defs=[
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)", "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?(?:interface|enum|type)\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*(?::\s*[^=]+)?=>", "function"),
        (r"^\s+(?:(?:public|private|protected|static|async|get|set)\s+)*(\w+)\s*\([^)]*\)\s*(?::\s*[^{]+)?\{\s*$", "method"),
    ], imports=[r"""^\s*import\s+.*?from\s+['"]([^'"]+)['"]""", r"""^\s*import\s+['"]([^'"]+)['"]""",
                r"""require\(\s*['"]([^'"]+)['"]\s*\)"""]),
    "java": dict(defs=[(_C_STYLE_TYPE, "class"), (_C_STYLE_METHOD, "method")],
                 imports=[r"^\s*import\s+(?:static\s+)?([\w.]+)"]),
    "csharp": dict(defs=[(_C_STYLE_TYPE, "class"), (_C_STYLE_METHOD, "method")],
                   imports=[r"^\s*using\s+(?:static\s+)?([\w.]+)\s*;"]),
    "kotlin": dict(defs=[(r"^\s*(?:\w+\s+)*fun\s+(?:<[^>]+>\s*)?(?:[\w.]+\.)?(\w+)", "function"),
                         (r"^\s*(?:\w+\s+)*(?:class|object|interface)\s+(\w+)", "class")],
                   imports=[r"^\s*import\s+([\w.]+)"]),
    "go": dict(defs=[(r"^func\s+(?:\([^)]*\)\s*)?(\w+)\s*[\(\[]", "function"),
                     (r"^type\s+(\w+)\s+(?:struct|interface)", "class")],
               imports=[r"^\s*import\s+(?:\w+\s+)?\"([^\"]+)\""], go_block=True),
    "php": dict(defs=[(r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*function\s+&?(\w+)", "function"),
                      (r"^\s*(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+(\w+)", "class")],
                imports=[r"^\s*use\s+([\w\\]+)", r"""(?:require|include)(?:_once)?\s*\(?\s*['"]([^'"]+)['"]"""]),
    "rust": dict(defs=[(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)", "function"),
                       (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+(\w+)", "class")],
                 imports=[r"^\s*(?:pub\s+)?use\s+([\w:]+)", r"^\s*mod\s+(\w+)\s*;"]),
    "c": dict(defs=[(r"^\s*(?:class|struct)\s+(\w+)[^;]*$", "class"),
                    (r"^(?!\s*(?:if|for|while|switch|return|else|do)\b)[A-Za-z_][\w\s:<>,\*&~]*?[\s\*&](\w+)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{?\s*$", "function")],
              imports=[r"^\s*#\s*include\s+[<\"]([^>\"]+)[>\"]"]),
    "swift": dict(defs=[(r"^\s*(?:\w+\s+)*func\s+(\w+)", "function"),
                        (r"^\s*(?:\w+\s+)*(?:class|struct|enum|protocol)\s+(\w+)", "class")],
                  imports=[r"^\s*import\s+(\w+)"]),
    "shell": dict(defs=[(r"^\s*(?:function\s+)?(\w+)\s*\(\)\s*\{", "function")],
                  imports=[r"^\s*(?:source|\.)\s+(\S+)"]),
    "ruby": dict(defs=[(r"^\s*def\s+(?:self\.)?(\w+[?!=]?)", "function"),
                       (r"^\s*(?:class|module)\s+(\w+)", "class")],
                 imports=[r"""^\s*require(?:_relative)?\s+['"]([^'"]+)['"]"""], ruby_end=True),
}
_ALIAS = {"typescript": "javascript", "cpp": "c"}
_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`[^`]*`')
_COMMENT_RE = re.compile(r"//.*$|/\*.*?\*/")
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _strip(line: str) -> str:
    return _COMMENT_RE.sub("", _STRING_RE.sub('""', line))


def _find_end(lines: list[str], start: int, spec: dict) -> int:
    """Last line of the definition that starts at `start` (1-based)."""
    n = len(lines)
    if spec.get("ruby_end"):
        indent = len(lines[start - 1]) - len(lines[start - 1].lstrip())
        for i in range(start + 1, n + 1):
            ln = lines[i - 1]
            if ln.strip() == "end" and len(ln) - len(ln.lstrip()) == indent:
                return i
        return start
    depth, seen = 0, False
    for i in range(start, n + 1):
        code = _strip(lines[i - 1])
        for ch in code:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
        if seen and depth <= 0:
            return i
        if not seen and (";" in code or i - start >= 6):
            return i if ";" in code else start
    return n if seen else start


def parse_generic(rel: str, text: str, language: str) -> ParsedFile:
    spec = LANGS[_ALIAS.get(language, language)]
    lines = split_lines(text)
    pf = ParsedFile(rel, Category.SOURCE_CODE, f"regex_{language}")
    defs = [(re.compile(p), k) for p, k in spec["defs"]]

    # imports
    imp_res = [re.compile(p) for p in spec["imports"]]
    in_go_block = False
    for i, ln in enumerate(lines, 1):
        if spec.get("go_block"):
            if re.match(r"^\s*import\s*\($", ln):
                in_go_block = True
                continue
            if in_go_block:
                if ln.strip() == ")":
                    in_go_block = False
                else:
                    m = re.match(r'^\s*(?:\w+\s+)?"([^"]+)"', ln)
                    if m:
                        pf.refs.append(Ref("import", m.group(1), rel, i))
                continue
        for rx in imp_res:
            m = rx.search(ln)
            if m:
                pf.refs.append(Ref("import", m.group(1), rel, i))
                break

    # definitions
    found: list[tuple[int, int, str, str]] = []   # start, end, name, kind
    for i, ln in enumerate(lines, 1):
        for rx, kind in defs:
            m = rx.match(ln)
            if m and m.group(1) not in _KEYWORDS:
                found.append((i, _find_end(lines, i, spec), m.group(1), kind))
                break

    symbols: list[tuple[int, int, str, str, str]] = []   # start, end, name, kind, qualified
    classes: list[tuple[int, int, str]] = []
    funcs: list[tuple[int, int]] = []
    for s, e, name, kind in sorted(found):
        if any(fs < s <= fe for fs, fe in funcs):      # nested function: part of its parent
            continue
        parent = next((c for c in reversed(classes) if c[0] < s <= c[1]), None)
        if kind == "method" and parent is None:        # indented "method"-looking line outside any class
            continue
        if kind == "class":
            classes.append((s, e, f"{parent[2]}.{name}" if parent else name))
            symbols.append((s, e, name, "class", classes[-1][2]))
        else:
            qn = f"{parent[2]}.{name}" if parent else name
            symbols.append((s, e, name, "method" if parent else "function", qn))
            funcs.append((s, e))

    covered: list[tuple[int, int]] = []
    for s, e, name, kind, qn in symbols:
        sig = lines[s - 1].strip()[:200]
        pf.symbols.append(Symbol(name, qn, kind, rel, s, e, sig))
        if kind == "class":
            child_starts = [cs for cs, _, _, ck, _ in symbols if s < cs <= e and ck != "class"]
            hend = (min(child_starts) - 1) if child_starts else e
            if hend >= s:
                add_range_chunks(pf, lines, s, hend, "class", title=qn, symbol=qn)
                covered.append((s, hend))
        else:
            add_range_chunks(pf, lines, s, e, kind, title=qn, symbol=qn)
            covered.append((s, e))
            seen: set[str] = set()
            for j in range(s, e + 1):
                for m in _CALL_RE.finditer(_strip(lines[j - 1])):
                    c = m.group(1)
                    if c != name and c not in _KEYWORDS and c not in seen and len(seen) < 200:
                        seen.add(c)
                        pf.refs.append(Ref("call", c, rel, j, {"caller": qn}))

    # remaining non-blank lines outside any symbol chunk
    cov = set()
    for s, e in covered:
        cov.update(range(s, e + 1))
    rest = [(i, i) for i, ln in enumerate(lines, 1) if i not in cov and ln.strip()]
    for s, e in merge_ranges(rest, gap=2):
        add_range_chunks(pf, lines, s, e, "module_code", title=rel)
    return pf


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    text = read_text(path)
    lang = rec.language or ""
    if lang == "python":
        try:
            return parse_python(rel, text)
        except SyntaxError as exc:
            return parse_plain(rel, text, Category.SOURCE_CODE, "module_code", "text_windows",
                               error=f"Python syntax error at line {exc.lineno}; indexed as plain text.")
    if _ALIAS.get(lang, lang) in LANGS:
        return parse_generic(rel, text, lang)
    return parse_plain(rel, text, Category.SOURCE_CODE, "module_code", "text_windows")
