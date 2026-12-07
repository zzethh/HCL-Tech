"""Image parser: format + size for raster images, text labels for SVG diagrams.

No pixels are interpreted here. `meta["needs_vlm"]` marks images that a later vision-model step should caption.
The captions/alt text that docs give an image are attached later, in normalization, once paths are resolved.
"""
from __future__ import annotations

import struct
from pathlib import Path

from defusedxml import ElementTree as SafeET
from defusedxml.common import DefusedXmlException

from ..repository.models import Category, FileRecord
from .models import Chunk, ParsedFile

_SOF = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
MAX_LABELS = 200


def image_size(head: bytes, data: bytes):
    """(format, width, height) from file bytes, or (format, None, None)."""
    if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
        w, h = struct.unpack(">II", head[16:24])
        return "png", w, h
    if head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
        w, h = struct.unpack("<HH", head[6:10])
        return "gif", w, h
    if head[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in _SOF:
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return "jpeg", w, h
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
        return "jpeg", None, None
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        chunk = head[12:16]
        if chunk == b"VP8X" and len(head) >= 30:
            return "webp", 1 + int.from_bytes(head[24:27], "little"), 1 + int.from_bytes(head[27:30], "little")
        if chunk == b"VP8 " and len(head) >= 30:
            w, h = struct.unpack("<HH", head[26:30])
            return "webp", w & 0x3FFF, h & 0x3FFF
        if chunk == b"VP8L" and len(head) >= 25:
            b = int.from_bytes(head[21:25], "little")
            return "webp", (b & 0x3FFF) + 1, ((b >> 14) & 0x3FFF) + 1
        return "webp", None, None
    return "unknown", None, None


def _svg_labels(data: bytes) -> tuple[list[str], str]:
    root = SafeET.fromstring(data)
    labels, seen = [], set()
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in {"title", "desc", "text", "tspan"} and el.text and el.text.strip():
            t = " ".join(el.text.split())
            if t not in seen and len(labels) < MAX_LABELS:
                seen.add(t)
                labels.append(t)
    return labels, root.get("viewBox", "")


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    pf = ParsedFile(rel, Category.IMAGE, "image_meta")
    data = Path(path).read_bytes()
    if rel.lower().endswith(".svg"):
        try:
            labels, viewbox = _svg_labels(data)
        except (SafeET.ParseError, DefusedXmlException, ValueError) as exc:
            pf.error = f"Could not parse SVG: {str(exc)[:200]}"
            labels, viewbox = [], ""
        text = f"SVG image {rel}." + (f" Text labels in the diagram: {'; '.join(labels)}." if labels else " No text labels.")
        pf.meta.update({"format": "svg", "viewBox": viewbox, "labels": len(labels), "label_list": labels,
                        "needs_vlm": len(labels) < 3})
    else:
        fmt, w, h = image_size(data[:64], data)
        text = f"Image {rel} ({fmt}{f', {w}x{h}' if w else ''}). No visual description available yet."
        pf.meta.update({"format": fmt, "width": w, "height": h, "needs_vlm": True})
    pf.chunks.append(Chunk(rel, "image", text, title=rel, meta=dict(pf.meta)))
    return pf
