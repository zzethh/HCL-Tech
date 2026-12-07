"""PDF parser (PyMuPDF): one chunk per page (long pages split), page numbers kept for citations."""
from __future__ import annotations

from pathlib import Path

import pymupdf

from ..repository.models import Category, FileRecord
from .common import MAX_CHUNK_CHARS, line_windows
from .models import Chunk, ParsedFile

MAX_PAGES = 300
MIN_TEXT_CHARS = 20


def parse(path: Path, rel: str, rec: FileRecord) -> ParsedFile:
    pf = ParsedFile(rel, Category.PDF, "pymupdf")
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("PDF is password protected.")
        total = len(doc)
        meta = doc.metadata or {}
        pf.meta.update({"pages": total, "title": meta.get("title") or ""})
        if total > MAX_PAGES:
            pf.meta["truncated_at_page"] = MAX_PAGES
        no_text_pages = []
        for i in range(min(total, MAX_PAGES)):
            page = doc[i]
            text = page.get_text("text").strip()
            n_images = len(page.get_images())
            if len(text) < MIN_TEXT_CHARS:
                if n_images:
                    no_text_pages.append(i + 1)   # scanned / figure-only page: needs OCR or a vision model
                continue
            lines = text.split("\n")
            pieces = list(line_windows(lines, 1, len(lines)))
            for n, (s, e) in enumerate(pieces, 1):
                m = {"images_on_page": n_images}
                if len(pieces) > 1:
                    m["part"] = f"{n}/{len(pieces)}"
                pf.chunks.append(Chunk(rel, "pdf_page", "\n".join(lines[s - 1:e])[: MAX_CHUNK_CHARS * 2],
                                       page=i + 1, title=f"{rel} p.{i + 1}", meta=m))
        if no_text_pages:
            pf.meta["image_only_pages"] = no_text_pages
            pf.error = f"{len(no_text_pages)} page(s) have no extractable text (scanned/figure only); OCR not run."
    return pf
