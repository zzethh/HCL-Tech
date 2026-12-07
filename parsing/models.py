"""Universal output of every parser: chunks (retrievable text), symbols (named things), refs (unresolved links).

Refs are *raw* mentions (an import, a call, an image reference, a foreign key, a stack frame...).
The next stage (normalisation / entity resolution) turns them into graph edges.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from ..repository.models import Category


@dataclass
class Chunk:
    file: str                       # repository-relative path (the citation path)
    kind: str                       # function | class | module_code | doc_section | config | text | pdf_page |
                                    # image | api_endpoint | api_schema | sql_table | sql_statement | sql_script |
                                    # log_error | log_window | log_summary | test_summary | test_failure | ...
    text: str
    start_line: Optional[int] = None  # 1-based, inclusive (None for PDF pages)
    end_line: Optional[int] = None
    page: Optional[int] = None        # PDF page number (1-based)
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    id: str = ""                      # assigned by the pipeline: "<file>::<n>"


@dataclass
class Symbol:
    name: str
    qualified_name: str
    kind: str                       # function | method | class | table | endpoint | schema | test_case | ...
    file: str
    start_line: Optional[int]
    end_line: Optional[int]
    signature: str = ""
    docstring: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ref:
    kind: str                       # import | call | image | link | foreign_key | schema_ref | stack_frame | test_ref
    target: str                     # what is referred to (module, name, path, table...)
    file: str                       # where the mention is
    line: Optional[int] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedFile:
    path: str
    category: Category
    parser: str                     # which parser produced this (e.g. "python_ast", "regex_go", "text_windows")
    chunks: list[Chunk] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    refs: list[Ref] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None     # set when parsing failed or degraded

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParsedFile":
        return cls(path=d["path"], category=Category(d["category"]), parser=d["parser"],
                   chunks=[Chunk(**c) for c in d["chunks"]], symbols=[Symbol(**s) for s in d["symbols"]],
                   refs=[Ref(**r) for r in d["refs"]], meta=d["meta"], error=d["error"])
