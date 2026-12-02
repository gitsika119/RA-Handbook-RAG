"""Step 2: read the documents, split them by section, embed, save.

Usage:
    python ingest.py
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import config


@dataclass
class Chunk:
    doc: str        # file name, e.g. "ra_handbook.pdf"
    section: str    # heading the text sits under, e.g. "4.2 Lockouts"
    page: int | None
    text: str

    def embed_text(self) -> str:
        # Putting the doc + section name into the embedded text helps a lot:
        # a question about "lockouts" now matches the heading, not just the body.
        return f"{self.doc} — {self.section}\n\n{self.text}"


# ---------------------------------------------------------------- reading

def read_document(path: Path) -> list[tuple[str, int | None]]:
    """Return (line, page_number) pairs. Page is None for text files."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        lines = []
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for line in (page.extract_text() or "").splitlines():
                lines.append((line, page_no))
        return lines
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(line, None) for line in text.splitlines()]


# ---------------------------------------------------------------- splitting

MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^.!?]{2,80})$")  # "4.2 Lockouts"
CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9 &/,'()\-:]{3,80}$")                   # "FIRE SAFETY"


def heading_of(line: str) -> str | None:
    """If the line looks like a section heading, return the heading text."""
    s = line.strip()
    if not s or len(s) > 90:
        return None
    if m := MD_HEADING.match(s):
        return m.group(1).strip()
    if NUMBERED_HEADING.match(s):
        return s
    if CAPS_HEADING.match(s) and sum(c.isalpha() for c in s) >= 4:
        return s.title()
    return None


def split_into_sections(lines: list[tuple[str, int | None]], doc_name: str) -> list[Chunk]:
    """Group lines under the most recent heading."""
    sections: list[Chunk] = []
    title, page, body = "Introduction", None, []

    def flush():
        text = "\n".join(body).strip()
        if len(text) >= config.MIN_CHUNK_CHARS:
            sections.append(Chunk(doc_name, title, page, text))

    for line, page_no in lines:
        h = heading_of(line)
        if h:
            flush()
            title, page, body = h, page_no, []
        else:
            if page is None:
                page = page_no
            body.append(line.rstrip())
    flush()
    return sections


def split_long(chunk: Chunk) -> list[Chunk]:
    """Sections longer than MAX_CHUNK_CHARS are split on paragraph breaks."""
    if len(chunk.text) <= config.MAX_CHUNK_CHARS:
        return [chunk]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", chunk.text) if p.strip()]
    parts, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) > config.MAX_CHUNK_CHARS:
            parts.append(current)
            current = ""
        current = f"{current}\n\n{p}" if current else p
    if current:
        parts.append(current)
    if len(parts) == 1:
        return [chunk]
    return [
        Chunk(chunk.doc, f"{chunk.section} (part {i}/{len(parts)})", chunk.page, text)
        for i, text in enumerate(parts, start=1)
    ]


def chunk_document(path: Path) -> list[Chunk]:
    chunks = []
    for section in split_into_sections(read_document(path), path.name):
        chunks.extend(split_long(section))
    return chunks


# ---------------------------------------------------------------- embedding

def build_index(embedder=None, docs_dir: Path = config.DOCS_DIR) -> list[Chunk]:
    if embedder is None:
        from providers import get_embedder

        embedder = get_embedder()

    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in {".pdf", ".md", ".txt"})
    if not files:
        raise SystemExit(f"No .pdf/.md/.txt files found in {docs_dir}")

    print(f"Reading documents from {docs_dir}")
    chunks: list[Chunk] = []
    for f in files:
        doc_chunks = chunk_document(f)
        print(f"  {f.name}: {len(doc_chunks)} sections")
        chunks.extend(doc_chunks)

    print(f"Embedding {len(chunks)} chunks with {embedder.name}...")
    vectors = embedder.embed_documents([c.embed_text() for c in chunks])

    config.INDEX_DIR.mkdir(exist_ok=True)
    np.save(config.EMBEDDINGS_PATH, vectors)
    config.CHUNKS_PATH.write_text(json.dumps([asdict(c) for c in chunks], indent=2))
    # Remember which model built the index: questions must be embedded the same way.
    config.INDEX_META_PATH.write_text(json.dumps({"embedder": embedder.name}))
    print(f"Saved index to {config.INDEX_DIR}/")
    return chunks


if __name__ == "__main__":
    build_index()
