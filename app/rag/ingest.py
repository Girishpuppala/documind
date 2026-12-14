"""Load, clean, chunk, embed and store documents.

Command line:
    python -m app.rag.ingest data/sample          # ingest every supported file in a folder
    python -m app.rag.ingest report.pdf notes.md  # or specific files
    python -m app.rag.ingest --reset data/        # wipe the database first
"""

import argparse
import asyncio
import hashlib
import io
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from bs4 import BeautifulSoup
from psycopg_pool import AsyncConnectionPool
from pypdf import PdfReader

from app.config import Settings, get_settings
from app.llm import Embedder

SUPPORTED = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}


@dataclass
class LoadedDoc:
    title: str
    pages: list[str]  # one entry per PDF page; a single entry for other formats


@dataclass
class Chunk:
    text: str
    page: int | None


@dataclass
class IngestResult:
    document_id: int
    source: str
    title: str
    chunks: int
    status: str  # "added", "updated" or "unchanged"


# ---- load -----------------------------------------------------------------------


def load_bytes(name: str, data: bytes) -> LoadedDoc:
    ext = Path(name).suffix.lower()
    stem = Path(name).stem.replace("_", " ").replace("-", " ").strip()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or stem
        return LoadedDoc(title, pages)
    text = data.decode("utf-8", errors="replace")
    if ext in (".html", ".htm"):
        soup = BeautifulSoup(text, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else stem
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        return LoadedDoc(title or stem, [main.get_text("\n")])
    if ext in (".md", ".markdown"):
        m = re.search(r"^#\s+(.+)$", text, re.M)
        return LoadedDoc(m.group(1).strip() if m else stem, [text])
    if ext == ".txt":
        return LoadedDoc(stem, [text])
    raise ValueError(f"unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")


# ---- clean ----------------------------------------------------------------------


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated across PDF lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---- chunk ----------------------------------------------------------------------

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    return round(len(text.split()) / 0.75)


def _units(text: str, max_words: int) -> list[str]:
    """Paragraphs, split into sentences (and then words) only when too long."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para.split()) <= max_words:
            out.append(para)
            continue
        for sent in _SENTENCE.split(para):
            words = sent.split()
            for i in range(0, len(words), max_words):
                out.append(" ".join(words[i : i + max_words]))
    return out


def chunk_text(text: str, chunk_tokens: int = 600, overlap: float = 0.12, page: int | None = None) -> list[Chunk]:
    """Pack paragraphs into ~chunk_tokens chunks. Each chunk starts with the last ~overlap
    fraction of the previous one, so a fact split across a boundary is still found."""
    max_words = max(20, int(chunk_tokens * 0.75))
    overlap_words = int(max_words * overlap)
    chunks: list[Chunk] = []
    current: list[str] = []
    new_words = 0  # words in `current` that aren't carried-over overlap

    def words(units: list[str]) -> int:
        return sum(len(u.split()) for u in units)

    for unit in _units(text, max_words):
        if current and words(current) + len(unit.split()) > max_words and new_words > 0:
            chunks.append(Chunk("\n\n".join(current), page))
            carry: list[str] = []
            for u in reversed(current):  # take whole trailing units up to the overlap budget
                if words(carry) + len(u.split()) > overlap_words:
                    break
                carry.insert(0, u)
            if not carry and overlap_words:  # last paragraph is bigger than the budget: take its tail
                carry = [" ".join(current[-1].split()[-overlap_words:])]
            current, new_words = carry, 0
        current.append(unit)
        new_words += len(unit.split())
    if current and new_words > 0:
        chunks.append(Chunk("\n\n".join(current), page))
    return chunks


def chunk_document(doc: LoadedDoc, settings: Settings) -> list[Chunk]:
    paged = len(doc.pages) > 1
    out: list[Chunk] = []
    for i, page_text in enumerate(doc.pages, start=1):
        cleaned = clean_text(page_text)
        if cleaned:
            out.extend(chunk_text(cleaned, settings.chunk_tokens, settings.chunk_overlap, i if paged else None))
    return out


# ---- embed + store --------------------------------------------------------------


async def ingest_document(pool: AsyncConnectionPool, embedder: Embedder, settings: Settings,
                          source: str, doc: LoadedDoc, content_hash: str) -> IngestResult:
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT id, content_hash, chunk_count FROM documents WHERE source = %s", (source,))).fetchone()
    if row and row[1] == content_hash:
        return IngestResult(row[0], source, doc.title, row[2], "unchanged")

    chunks = chunk_document(doc, settings)
    if not chunks:
        raise ValueError(f"no text could be extracted from {source} (scanned PDF? try OCR first)")
    vectors = await embedder.embed([c.text for c in chunks], kind="document")

    async with pool.connection() as conn, conn.transaction():
        if row:
            await conn.execute("DELETE FROM documents WHERE id = %s", (row[0],))  # chunks cascade
        doc_id = (await (await conn.execute(
            "INSERT INTO documents (source, title, content_hash, chunk_count) VALUES (%s, %s, %s, %s) RETURNING id",
            (source, doc.title, content_hash, len(chunks)))).fetchone())[0]
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(doc_id, i, c.page, c.text, np.asarray(v, dtype=np.float32)) for i, (c, v) in enumerate(zip(chunks, vectors))],
            )
    return IngestResult(doc_id, source, doc.title, len(chunks), "updated" if row else "added")


async def ingest_bytes(pool: AsyncConnectionPool, embedder: Embedder, settings: Settings,
                       name: str, data: bytes) -> IngestResult:
    doc = load_bytes(name, data)
    return await ingest_document(pool, embedder, settings, name, doc, hashlib.sha256(data).hexdigest())


# ---- command line ---------------------------------------------------------------


def find_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED)
        elif p.is_file():
            files.append(p)
        else:
            print(f"skipping {p}: not found", file=sys.stderr)
    return files


async def _main(argv: list[str]) -> int:
    from app.db import init_db, reset_db

    ap = argparse.ArgumentParser(description="Ingest documents into DocuMind")
    ap.add_argument("paths", nargs="*", help="files or folders")
    ap.add_argument("--reset", action="store_true", help="delete everything first")
    args = ap.parse_args(argv)
    settings = get_settings()
    if args.reset:
        await reset_db(settings)
    files = find_files(args.paths)
    if not files:
        print("No supported files given." if args.paths else "Nothing to ingest.")
        return 0 if args.reset else 1
    pool = await init_db(settings)
    failures = 0
    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        embedder = Embedder(client, settings)
        for f in files:
            try:
                r = await ingest_bytes(pool, embedder, settings, f.name, f.read_bytes())
                print(f"{r.status:9} {f.name}: {r.chunks} chunks")
            except Exception as e:  # keep going with the other files
                failures += 1
                print(f"FAILED    {f.name}: {e}", file=sys.stderr)
    await pool.close()
    print(f"Done: {len(files) - failures} ok, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.platform == "win32":  # psycopg's async mode needs the selector event loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    raise SystemExit(asyncio.run(_main(sys.argv[1:])))
