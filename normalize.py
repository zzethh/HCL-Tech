"""
Chunks arrive in DIFFERENT forms:
  - code / doc / log chunks with different key names
    (e.g. "text" or "page_content" or "content"; "path" or "source" or "file_path")
  - chunks wrapped as {"payload": {...}} (Qdrant style) or {"page_content", "metadata"} (LangChain style)
  - image chunks from the VLM as key-value pairs
    (e.g. {"image": ..., "description": ..., "components": [...], "connections": [...]})

Normalization makes EVERY chunk have EXACTLY THE SAME KEYS (the standard schema below).
If a value is missing, the key is still there with an empty value (None or []).

STANDARD SCHEMA (every normalized chunk has all of these keys)

  id            stable unique ID (same chunk -> same ID)
  repo_id       which repository
  kind          function | class | method | code | doc | config | log | image
  text          the content (for images: the VLM description + components + connections)
  path          file path with forward slashes, e.g. "src/auth/views.py"
  start_line    first line (0 for images)
  end_line      last line  (0 for images)
  symbol        function/class name, e.g. "AuthService"           (None if not code)
  norm_symbol   simplified name, e.g. "authservice"               (used to match names)
  parent_symbol class that a method belongs to                    (None if not a method)
  imports       list of imported modules                          ([] if none)
  calls         list of called functions                          ([] if none)
  entities      list of components seen in an image               ([] if not image)
  relations     list of [from, to] arrows seen in an image        ([] if not image)
  logger        logger name in a log line, e.g. "auth.service"    (None if not log)
  log_level     ERROR / WARNING / INFO                            (None if not log)
  image_type    architecture_diagram / screenshot / erd ...       (None if not image)
  vector        embedding if one came with the chunk              (None otherwise)

MAIN FUNCTION

  normalize_all(items, repo_id) -> (normalized_chunks, skipped_items)

RUN THE DEMO
------------
  python -m codesense.normalize
"""

import hashlib
import re
import uuid
from pathlib import PurePosixPath



# 1. NAME MAPPING: different names that mean the same standard key.


KEY_ALIASES = {
    "text":          ("text", "page_content", "content", "chunk", "code", "document"),
    "path":          ("path", "file_path", "filepath", "source", "file", "filename",
                      "image_path", "image", "image_file"),
    "start_line":    ("start_line", "line_start", "start", "lineno"),
    "end_line":      ("end_line", "line_end", "end", "end_lineno"),
    "kind":          ("kind", "chunk_type", "type", "category"),
    "symbol":        ("symbol", "name", "function_name", "class_name"),
    "parent_symbol": ("parent_symbol", "parent", "parent_class"),
    "imports":       ("imports", "import_list", "dependencies"),
    "calls":         ("calls", "called_functions", "function_calls"),
    "logger":        ("logger", "logger_name", "module"),
    "log_level":     ("log_level", "level", "severity"),
    "vector":        ("vector", "embedding", "embeddings"),
}

# Image (VLM) key-value names
IMAGE_KEYS = {
    "description": ("description", "summary", "caption", "explanation", "text", "content"),
    "entities":    ("entities", "components", "nodes", "boxes", "elements", "objects", "services"),
    "relations":   ("relations", "relationships", "connections", "edges", "arrows", "flows", "links"),
    "image_type":  ("image_type", "diagram_type", "type", "category"),
}

# Names inside a component dict, e.g. {"label": "Auth Service"}
COMPONENT_NAME_KEYS = ("name", "label", "title", "id", "text")
# Names inside an arrow dict, e.g. {"source": "A", "target": "B"}
ARROW_FROM_KEYS = ("from", "source", "src", "start")
ARROW_TO_KEYS = ("to", "target", "dst", "end")

VALID_KINDS = {"function", "class", "method", "code", "doc", "config", "log", "image"}
CODE_EXTS = (".py", ".js", ".ts", ".java", ".go", ".cpp", ".cs", ".php")
DOC_EXTS = (".md", ".rst", ".txt")
CONFIG_EXTS = (".yaml", ".yml", ".json", ".toml", ".ini")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif")



# 2. SMALL HELPERS

def pick(data: dict, names: tuple, default=None):
    """Return the value of the first name that exists in data (else default)."""
    for name in names:
        if data.get(name) is not None:
            return data[name]
    return default


def as_list(value) -> list:
    """Make sure a value is a list: None -> [], "a" -> ["a"], ["a"] -> ["a"]."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def normalize_path(path) -> str:
    """'src\\auth\\views.py' or './src/auth/views.py' -> 'src/auth/views.py'."""
    return str(path or "").replace("\\", "/").lstrip("./")


def clean_text(text) -> str:
    """Unify line endings and remove trailing spaces, WITHOUT changing the number of lines."""
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n"))


def norm_name(name) -> str | None:
    """'User Service' / 'user_service' / 'UserService' -> 'userservice' (used to match names)."""
    if not name:
        return None
    return re.sub(r"[^a-z0-9]", "", str(name).lower()) or None


def make_id(repo_id: str, path: str, start: int, end: int, text: str) -> str:
    """Stable ID: the same chunk always gets the same ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{repo_id}:{path}:{start}:{end}:{text[:200]}"))


# 3. UNWRAP: get one flat dict out of any wrapper

def unwrap(item) -> dict:
    """
    Turn any wrapper into one flat dict:
      Qdrant point object   -> its payload (+ its vector)
      {"payload": {...}}     -> the payload (+ "vector" if present)
      LangChain style        -> {"text": page_content, **metadata}
      plain dict             -> as it is
    """
    if hasattr(item, "payload"):                                   # Qdrant point object
        flat = dict(item.payload or {})
        if getattr(item, "vector", None) is not None:
            flat.setdefault("vector", item.vector)
    elif hasattr(item, "page_content"):                            # LangChain Document object
        flat = {"text": item.page_content, **(item.metadata or {})}
    elif isinstance(item, dict) and isinstance(item.get("payload"), dict):
        flat = dict(item["payload"])                               # Qdrant JSON style
        if item.get("vector") is not None:
            flat.setdefault("vector", item["vector"])
    elif isinstance(item, dict):
        flat = dict(item)                                          # plain dict
    else:
        raise ValueError(f"unsupported input type: {type(item).__name__}")

    if "page_content" in flat:                                     # LangChain style dict
        text = flat.pop("page_content")
        flat = {**flat, **(flat.pop("metadata", None) or {}), "text": text}

    vector = flat.get("vector")
    if isinstance(vector, dict):                                   # named vectors {"dense": [...]}
        flat["vector"] = next(iter(vector.values()), None)
    return flat


# 4. DECIDE THE KIND (function, doc, image, etc)

def detect_kind(flat: dict, path: str) -> str:
    """Use the given kind if valid; else 'image' if it has image keys; else guess from extension."""
    given = pick(flat, KEY_ALIASES["kind"])
    if given in VALID_KINDS:
        return given
    if any(k in flat for k in IMAGE_KEYS["entities"] + IMAGE_KEYS["relations"]):
        return "image"
    ext = PurePosixPath(path.lower()).suffix
    if ext in IMAGE_EXTS:
        return "image"
    if ext == ".log":
        return "log"
    if ext in DOC_EXTS:
        return "doc"
    if ext in CONFIG_EXTS:
        return "config"
    if ext in CODE_EXTS:
        return "function" if pick(flat, KEY_ALIASES["symbol"]) else "code"
    return "doc"


# 5. IMAGE KEY-VALUE PAIRS -> standard fields

def component_name(item) -> str | None:
    """'Auth Service' or {'label': 'Auth Service'} -> 'Auth Service'."""
    if isinstance(item, str):
        return item.strip() or None
    if isinstance(item, dict):
        value = pick(item, COMPONENT_NAME_KEYS)
        return str(value).strip() if value else None
    return None


def arrow_pair(item):
    """['A','B'] / {'from':'A','to':'B'} / {'source':'A','target':'B'} / 'A -> B'  ->  ['A','B']."""
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        a, b = component_name(item[0]), component_name(item[1])
    elif isinstance(item, dict):
        a = component_name(pick(item, ARROW_FROM_KEYS))
        b = component_name(pick(item, ARROW_TO_KEYS))
    elif isinstance(item, str) and "->" in item:
        a, b = (part.strip() for part in item.split("->", 1))
    else:
        return None
    return [a, b] if a and b else None


def image_fields(flat: dict) -> dict:
    """Read the VLM key-value pairs and return the standard image fields."""
    description = str(pick(flat, IMAGE_KEYS["description"], "")).strip()

    # Components (no duplicates)
    entities = []
    for item in as_list(pick(flat, IMAGE_KEYS["entities"])):
        name = component_name(item)
        if name and name not in entities:
            entities.append(name)

    # Arrows (no duplicates); every arrow end is also a component
    relations = []
    for item in as_list(pick(flat, IMAGE_KEYS["relations"])):
        pair = arrow_pair(item)
        if pair and pair not in relations:
            relations.append(pair)
            for name in pair:
                if name not in entities:
                    entities.append(name)

    # The searchable text: description + component names + arrows
    lines = [description] if description else []
    if entities:
        lines.append("Components: " + ", ".join(entities))
    if relations:
        lines.append("Connections: " + "; ".join(f"{a} -> {b}" for a, b in relations))

    image_type = pick(flat, IMAGE_KEYS["image_type"])
    return {
        "text": "\n".join(lines),
        "entities": entities,
        "relations": relations,
        "image_type": image_type if image_type != "image" else None,
    }



# 6. ONE ITEM -> ONE STANDARD CHUNK

def normalize_one(item, repo_id: str) -> dict:
    flat = unwrap(item)                                            # any wrapper -> flat dict
    path = normalize_path(pick(flat, KEY_ALIASES["path"]))
    if not path:
        raise ValueError("no path")
    kind = detect_kind(flat, path)

    if kind == "image":                                            # VLM key-value pairs
        fields = image_fields(flat)
        text = clean_text(fields["text"])
        start, end = 0, 0
    else:                                                          # code / doc / log / config
        fields = {}
        text = clean_text(pick(flat, KEY_ALIASES["text"], ""))
        start = int(pick(flat, KEY_ALIASES["start_line"], 1))
        end = int(pick(flat, KEY_ALIASES["end_line"], start + text.count("\n")))

    if not text.strip():
        raise ValueError("empty text")
    if start > end:
        raise ValueError("start_line > end_line")

    symbol = pick(flat, KEY_ALIASES["symbol"]) if kind in ("function", "class", "method") else None

    # The standard chunk: SAME KEYS for every chunk, always in the same order
    return {
        "id":            make_id(repo_id, path, start, end, text),
        "repo_id":       repo_id,
        "kind":          kind,
        "text":          text,
        "path":          path,
        "start_line":    start,
        "end_line":      end,
        "symbol":        symbol,
        "norm_symbol":   norm_name(symbol),
        "parent_symbol": pick(flat, KEY_ALIASES["parent_symbol"]) if kind == "method" else None,
        "imports":       as_list(pick(flat, KEY_ALIASES["imports"])),
        "calls":         as_list(pick(flat, KEY_ALIASES["calls"])),
        "entities":      fields.get("entities", []),
        "relations":     fields.get("relations", []),
        "logger":        pick(flat, KEY_ALIASES["logger"]) if kind == "log" else None,
        "log_level":     pick(flat, KEY_ALIASES["log_level"]) if kind == "log" else None,
        "image_type":    fields.get("image_type"),
        "vector":        pick(flat, KEY_ALIASES["vector"]),
    }



# 7. MAIN FUNCTION: all items -> standard chunks

def normalize_all(items: list, repo_id: str) -> tuple[list[dict], list[dict]]:
    """
    Input : list of chunks in any form.
    Output: (normalized_chunks, skipped)
            normalized_chunks -> all have the same keys (standard schema)
            skipped           -> [{"item": ..., "reason": ...}] for anything we could not use
    """
    normalized, skipped, seen = [], [], set()
    for item in items:
        try:
            chunk = normalize_one(item, repo_id)
        except (ValueError, TypeError) as err:
            label = item.get("path", "?") if isinstance(item, dict) else getattr(item, "id", "?")
            skipped.append({"item": str(label), "reason": str(err)})
            continue

        # Remove exact duplicates (same file + same text)
        fingerprint = hashlib.sha256(f"{chunk['path']}|{chunk['text']}".encode("utf-8")).hexdigest()
        if fingerprint in seen:
            skipped.append({"item": chunk["path"], "reason": "duplicate"})
            continue
        seen.add(fingerprint)
        normalized.append(chunk)
    return normalized, skipped



if __name__ == "__main__":
    import json

    examples = [
        # code chunk: plain dict, Windows path
        {"text": "class AuthService:\n    def login(self, email, password):\n"
                 "        return check_password(email, password)",
         "path": "src\\auth\\service.py", "start_line": 1, "end_line": 3, "kind": "class",
         "symbol": "AuthService", "imports": ["auth.models"], "calls": ["check_password"]},
        # doc chunk: LangChain style
        {"page_content": "## Login\nThe AuthService checks credentials using check_password.",
         "metadata": {"source": "README.md", "line_start": 20, "line_end": 21}},
        # log chunk: Qdrant style, with a vector
        {"id": 7, "vector": [0.1, 0.2, 0.3],
         "payload": {"content": "ERROR auth.service: login failed", "file_path": "logs/app.log",
                     "line_start": 118, "line_end": 118, "logger": "auth.service", "level": "ERROR"}},
        # image chunk: VLM key-value pairs
        {"image": "docs/architecture.png", "type": "architecture_diagram",
         "description": "Shows how a login request flows through the system.",
         "components": [{"label": "Web UI"}, {"label": "Auth Service"}, "Database"],
         "connections": [{"source": "Web UI", "target": "Auth Service"}, "Auth Service -> Database"]},
        # bad chunk (no text) -> skipped
        {"path": "src/empty.py", "text": "   "},
    ]

    chunks, skipped = normalize_all(examples, repo_id="demo")
    for chunk in chunks:
        print(json.dumps(chunk, indent=2))
    print("Skipped:", skipped)
    print("All chunks have the same keys:", len({tuple(c.keys()) for c in chunks}) == 1)