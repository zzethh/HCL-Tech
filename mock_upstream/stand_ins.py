"""In-memory stand-ins for team modules that are imported but not committed yet.

parsing/ imports  <pkg>.repository and <pkg>.repository.models  (Category, FileRecord, RepositoryManager, State)
retrieval/query_processor.py imports  <pkg>.retrieval.models  (ChatTurn, Modality, RouteDecision, RouteType, SubQuery)

install() registers minimal versions in sys.modules only when the real module cannot be imported,
so the teammates' real files take over as soon as they are committed. Nothing is written to their folders.
The field names are taken from how their code uses these objects.
"""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional

PKG = __package__.split(".")[0]


class Category(str, Enum):
    SOURCE_CODE = "source_code"
    DOC_CONFIG = "doc_config"
    PDF = "pdf"
    IMAGE = "image"
    API_SPEC = "api_spec"
    SQL = "sql"
    LOG = "log"
    TEST_REPORT = "test_report"


@dataclass
class FileRecord:
    path: str
    category: Category
    language: Optional[str] = None
    size: int = 0


class State(str, Enum):
    PARSING = "parsing"
    PARSED = "parsed"


class RepositoryManager:  # only referenced by parsing/pipeline.py, which the mock does not call
    pass


class Modality(str, Enum):
    CODE = "code"
    DOC = "doc"
    IMAGE = "image"
    LOG = "log"
    SCHEMA = "schema"
    API_SPEC = "api_spec"
    TEST = "test"


class RouteType(str, Enum):
    DIRECT = "direct"
    CONTEXTUAL = "contextual"
    AGENTIC_MULTI_STEP = "agentic_multi_step"


@dataclass
class ChatTurn:
    user_query: str
    assistant_answer: str = ""
    rewritten_query: str = ""
    citations: List[dict] = field(default_factory=list)  # {"file_path": ..., "symbol_name": ...}


@dataclass
class RouteDecision:
    route: RouteType
    reason: str
    detected_modalities: List[str] = field(default_factory=list)
    detected_symbols: List[str] = field(default_factory=list)
    needs_graph: bool = False


@dataclass
class SubQuery:
    text: str
    target_modalities: List[str] = field(default_factory=list)
    use_graph: bool = False
    reason: str = ""


def _missing(name: str) -> bool:
    try:
        importlib.import_module(name)
        return False
    except ImportError:
        return True


def _register(name: str, **attrs: Any) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__dict__["__codesense_stand_in__"] = True
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, module)


def install() -> List[str]:
    """Register whichever stand-ins are needed. Returns the module names that were stood in."""
    used = []
    if _missing(f"{PKG}.repository.models"):
        _register(f"{PKG}.repository", RepositoryManager=RepositoryManager, State=State)
        _register(f"{PKG}.repository.models", Category=Category, FileRecord=FileRecord, State=State)
        used.append(f"{PKG}.repository")
    if _missing(f"{PKG}.retrieval.models"):
        _register(f"{PKG}.retrieval.models", ChatTurn=ChatTurn, Modality=Modality, RouteDecision=RouteDecision,
                  RouteType=RouteType, SubQuery=SubQuery)
        used.append(f"{PKG}.retrieval.models")
    return used
