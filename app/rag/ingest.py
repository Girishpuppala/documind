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
    section: str | None = None  # e.g. "Volume 2 - Nonimmigrants › Part F - Students (F, M) › Chapter 5 - ..."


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

# Bump this when cleaning or chunking changes: already-ingested files are then processed
# again on the next ingest instead of being skipped as "unchanged".
INGEST_VERSION = 3

# Menu and widget text from web pages saved as PDF (USCIS pages have these)
_JUNK_LINE = re.compile(r"^(MENU|Guidance|Read More|Resources \(\d+\)|Appendices \(\d+\)|Updates ?\(\d+\)"
                        r"|Last Reviewed/Updated: .*)$", re.I)
_FOOTNOTES = re.compile(r"^Footnotes$", re.I)
_LONE_MARKER = re.compile(r"^\[\d+\]$")  # footnote markers left on their own line
_FOOTNOTE = re.compile(r"^\[\^ ?(\d+)\]\s*")  # "[^ 70] See 8 CFR ..." at the start of a footnote


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"[\ue000-\uf8ff]", "", text)  # icon-font glyphs from web pages saved as PDF
    # A hyphen at a line break: "practi-\ncal" is one word split by the line; "I-\n765" or
    # "F-\n1" is a real hyphen that happens to fall at the end of a line, so keep it.
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
    # Footnote markers stuck to a word ("...training.[59]") look like citation numbers to the
    # model. The footnotes themselves are kept, as "Footnote 59: ...".
    text = re.sub(r"(?<=[\w.,;:)”’\"])\[\d{1,3}\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_repeated_lines(pages: list[str], share: float = 0.5) -> list[str]:
    """Drop lines that repeat on at least half the pages, such as a browser's print header and
    footer ("12/11/26, 12:37 PM Chapter 5 | USCIS", "https://... 3/20"). Digits are ignored when
    comparing, so a changing page number still counts as the same line."""
    if len(pages) < 3:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    counts: dict[str, int] = {}
    for page in pages:
        for k in {key(line) for line in page.splitlines() if line.strip() and len(line) < 250}:
            counts[k] = counts.get(k, 0) + 1
    limit = max(3, share * len(pages))
    repeated = {k for k, n in counts.items() if n >= limit}
    return ["\n".join(line for line in page.splitlines() if key(line) not in repeated) for page in pages]


# ---- sections ---------------------------------------------------------------------

_LEVELS = ["volume", "part", "chapter", "section", "subsection"]
_VOLUME = re.compile(r"^Volume \d+ ?[-–] \S.{1,120}$")
_PART = re.compile(r"^Part [A-Z]{1,2} ?[-–] \S.{1,120}$")
_CHAPTER = re.compile(r"^Chapter \d+ ?[-–] \S.{1,120}$")
_LETTER = re.compile(r"^[A-Z]\. \S.{1,90}$")  # "C. F-1 Student Optional Practical Training"
_NUMBER = re.compile(r"^\d{1,2}\. \S.{1,90}$")  # "2. Post-Completion OPT"
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _looks_like_title(text: str) -> bool:
    """Short, no sentence punctuation at the end, mostly Capitalized Words. This separates
    headings like "B. Eligibility Requirements" from list items like "1. Apply within 60 days."""
    if len(text) > 95 or text.endswith((".", ";", ":", ",", "?")):
        return False
    words = [w for w in re.findall(r"[A-Za-z][\w'’-]*", text) if len(w) > 3]
    return bool(words) and sum(w[0].isupper() for w in words) / len(words) >= 0.6


class SectionTracker:
    """Follows the document's headings so every passage knows where it sits, e.g.
    "Volume 2 - Nonimmigrants › Part F - Students (F, M) › Chapter 5 - Practical Training"."""

    def __init__(self) -> None:
        self.path: dict[str, str] = {}
        self.md: list[tuple[int, str]] = []

    @property
    def current(self) -> str | None:
        if self.md:
            return " › ".join(text for _, text in self.md)
        parts = [self.path[level] for level in _LEVELS if level in self.path]
        return " › ".join(parts) or None

    def _set(self, level: str, text: str) -> None:
        i = _LEVELS.index(level)
        for lower in _LEVELS[i:]:
            self.path.pop(lower, None)
        self.path[level] = text

    def update(self, line: str) -> bool:
        """If the line is a heading, move to it and return True."""
        m = _MD_HEADING.match(line)
        if m:
            level = len(m.group(1))
            self.md = [(lv, t) for lv, t in self.md if lv < level] + [(level, m.group(2))]
            return True
        if _VOLUME.match(line):
            self._set("volume", line)
        elif _PART.match(line):
            self._set("part", line)
        elif _CHAPTER.match(line):
            self._set("chapter", line)
        elif _LETTER.match(line) and _looks_like_title(line[3:]):
            self._set("section", line)
        elif _NUMBER.match(line) and "section" in self.path and _looks_like_title(line.split(". ", 1)[1]):
            self._set("subsection", line)
        else:
            return False
        return True

    def footnotes(self) -> None:
        """Footnotes come at the end of a chapter: file them under the chapter, not its last section."""
        if "chapter" in self.path:
            self._set("section", "Footnotes")

    def breadcrumb(self, line: str) -> bool:
        """Web pages saved as PDF start with "Home > Policy Manual > Volume 2 - ... > Part F - ... >".
        Use it to set the section, then drop it from the text."""
        if not (line.startswith("Home >") or line.count(" > ") >= 2):
            return False
        for segment in line.split(">"):
            if segment.strip():
                self.update(segment.strip())
        return True


# ---- chunk ----------------------------------------------------------------------

# Split long text after sentence ends and semicolons (long lists of requirements use ";").
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")


@dataclass
class Unit:
    """A paragraph (or piece of one) with where it came from."""
    text: str
    page: int | None
    section: str | None
    heading: bool = False  # the heading line itself


def estimate_tokens(text: str) -> int:
    return round(len(text.split()) / 0.75)


def _split_long(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    out: list[str] = []
    for sent in _SENTENCE.split(text):
        words = sent.split()
        for i in range(0, len(words), max_words):
            out.append(" ".join(words[i : i + max_words]))
    return out


def document_units(pages: list[str], max_words: int, paged: bool) -> list[Unit]:
    """Clean every page, follow its headings and break it into paragraph units.
    A paragraph that runs onto the next page stays one paragraph (credited to the page it
    starts on), so a sentence is never cut in half at a page break."""
    if paged:
        pages = remove_repeated_lines(pages)
    tracker = SectionTracker()
    units: list[Unit] = []
    buf: list[str] = []
    buf_page: list[int | None] = [None]  # page the buffered paragraph started on

    def flush(section: str | None) -> None:
        text = " ".join(buf).strip()
        buf.clear()
        for piece in _split_long(text, max_words):
            if piece:
                units.append(Unit(piece, buf_page[0], section))

    for page_no, raw in enumerate(pages, start=1):
        page = page_no if paged else None
        for line in clean_text(raw).split("\n"):
            line = line.strip()
            before = tracker.current  # text read so far belongs to this section
            if not line:
                flush(before)
                continue
            if _LONE_MARKER.match(line) or _JUNK_LINE.match(line):
                continue
            if _FOOTNOTES.match(line):  # chapter footnotes get their own section
                flush(before)
                tracker.footnotes()
                continue
            if tracker.breadcrumb(line):
                flush(before)
                continue
            line = _FOOTNOTE.sub(lambda m: f"Footnote {m.group(1)}: ", line)
            if tracker.update(line):
                flush(before)
                units.append(Unit(_MD_HEADING.sub(r"\2", line), page, tracker.current, heading=True))
                continue
            if not buf:
                buf_page[0] = page
            buf.append(line)
    flush(tracker.current)
    return units


def chunk_units(units: list[Unit], chunk_tokens: int = 600, overlap: float = 0.12) -> list[Chunk]:
    """Pack units into ~chunk_tokens chunks that never cross a section boundary, so each chunk
    is about one topic. Each chunk starts with the last ~overlap fraction of the previous one in
    the same section. A section with only a heading and no text of its own (like a line of a
    table of contents, or "Chapter 5" right before "A. General") is merged into the next one."""
    max_words = max(20, int(chunk_tokens * 0.75))
    overlap_words = int(max_words * overlap)

    groups: list[list[Unit]] = []
    for u in units:
        if groups and (groups[-1][-1].section == u.section or all(x.heading for x in groups[-1])):
            groups[-1].append(u)
        else:
            groups.append([u])

    def words(us: list[Unit]) -> int:
        return sum(len(u.text.split()) for u in us)

    chunks: list[Chunk] = []
    for group in groups:
        current: list[Unit] = []
        new: list[Unit] = []  # units in `current` that aren't carried-over overlap

        def emit() -> None:
            # A merged group can mix sections: label the chunk with the one most of its words are in.
            weight: dict[str | None, int] = {}
            for u in new:
                weight[u.section] = weight.get(u.section, 0) + len(u.text.split())
            section = max(weight, key=lambda k: weight[k])
            chunks.append(Chunk("\n\n".join(u.text for u in current), new[0].page, section))

        for u in group:
            if current and new and words(current) + len(u.text.split()) > max_words:
                emit()
                carry: list[Unit] = []
                for prev in reversed(current):  # whole trailing units up to the overlap budget
                    if words(carry) + len(prev.text.split()) > overlap_words:
                        break
                    carry.insert(0, prev)
                if not carry and overlap_words:  # last unit is bigger than the budget: take its tail
                    last = current[-1]
                    carry = [Unit(" ".join(last.text.split()[-overlap_words:]), last.page, last.section)]
                current, new = carry, []
            current.append(u)
            new.append(u)
        if current and new:
            emit()
    return chunks


def chunk_text(text: str, chunk_tokens: int = 600, overlap: float = 0.12, page: int | None = None) -> list[Chunk]:
    """Chunk plain text that has no headings (kept for simple uses and tests)."""
    max_words = max(20, int(chunk_tokens * 0.75))
    units = [Unit(p, page, None) for para in re.split(r"\n\s*\n", text)
             for p in _split_long(" ".join(para.split()), max_words) if p]
    return chunk_units(units, chunk_tokens, overlap)


def chunk_document(doc: LoadedDoc, settings: Settings) -> list[Chunk]:
    max_words = max(20, int(settings.chunk_tokens * 0.75))
    units = document_units(doc.pages, max_words, paged=len(doc.pages) > 1)
    return chunk_units(units, settings.chunk_tokens, settings.chunk_overlap)


def embedding_text(title: str, chunk: Chunk) -> str:
    """What gets embedded: the passage plus where it sits. A passage that never says "F-1"
    still matches F-1 questions when its heading path does."""
    header = f"{title}\n{chunk.section}" if chunk.section else title
    return f"{header}\n\n{chunk.text}"


# ---- embed + store --------------------------------------------------------------


class TooLarge(ValueError):
    """A document over the size limit for private uploads (refused before paying for embeddings)."""


async def ingest_document(pool: AsyncConnectionPool, embedder: Embedder, settings: Settings,
                          source: str, doc: LoadedDoc, content_hash: str, *, owner: str | None = None,
                          ttl_hours: float | None = None, max_chunks: int | None = None) -> IngestResult:
    """Chunk, embed and store a document. `owner` makes it a private upload (with `ttl_hours`
    until it's deleted); `max_chunks` refuses documents that are too long."""
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT id, content_hash, chunk_count FROM documents WHERE source = %s", (source,))).fetchone()
    if row and row[1] == content_hash:
        return IngestResult(row[0], source, doc.title, row[2], "unchanged")

    chunks = chunk_document(doc, settings)
    if not chunks:
        raise ValueError(f"no text could be extracted from {source} (scanned PDF? try OCR first)")
    if max_chunks and len(chunks) > max_chunks:
        raise TooLarge(f"too long for this demo: {len(chunks)} passages, the limit is {max_chunks} "
                       f"(about {max_chunks * 3 // 5} pages)")
    vectors = await embedder.embed([embedding_text(doc.title, c) for c in chunks], kind="document")

    async with pool.connection() as conn, conn.transaction():
        if row:
            await conn.execute("DELETE FROM documents WHERE id = %s", (row[0],))  # chunks cascade
        doc_id = (await (await conn.execute(
            "INSERT INTO documents (source, title, content_hash, chunk_count, owner, expires_at) "
            "VALUES (%s, %s, %s, %s, %s, now() + make_interval(secs => %s)) RETURNING id",
            (source, doc.title, content_hash, len(chunks), owner,
             ttl_hours * 3600 if owner and ttl_hours else None))).fetchone())[0]
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, section, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [(doc_id, i, c.page, c.section, c.text, np.asarray(v, dtype=np.float32))
                 for i, (c, v) in enumerate(zip(chunks, vectors))],
            )
    return IngestResult(doc_id, source, doc.title, len(chunks), "updated" if row else "added")


async def ingest_bytes(pool: AsyncConnectionPool, embedder: Embedder, settings: Settings,
                       name: str, data: bytes, *, source: str | None = None, owner: str | None = None,
                       ttl_hours: float | None = None, max_chunks: int | None = None) -> IngestResult:
    doc = load_bytes(name, data)
    content_hash = hashlib.sha256(f"v{INGEST_VERSION}:".encode() + data).hexdigest()
    return await ingest_document(pool, embedder, settings, source or name, doc, content_hash, owner=owner,
                                 ttl_hours=ttl_hours, max_chunks=max_chunks)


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
