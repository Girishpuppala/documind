"""Hybrid retrieval: vector search + keyword (full-text) search, merged with Reciprocal Rank
Fusion, then optionally reranked."""

import math
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.llm import Embedder
from app.rag.query import is_broad, normalize_query
from app.rag.rerank import Reranker

Mode = Literal["hybrid", "vector", "keyword"]
_WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    source: str
    title: str
    page: int | None
    text: str
    section: str | None = None  # heading path, e.g. "Volume 2 - ... › Part F - ... › Chapter 5 - ..."
    chunk_index: int = 0
    scores: dict[str, float] = field(default_factory=dict)  # vector, keyword, fused, rerank
    ranks: dict[str, int] = field(default_factory=dict)  # position in each result list
    context_before: str = ""  # end of the previous passage in the same section
    context_after: str = ""  # start of the next passage in the same section
    private: bool = False  # from a visitor's private upload


PRIVATE_PREFIX = "private:"


def private_source(owner: str, name: str) -> str:
    """How a private upload's name is stored: unique per visitor, so two visitors' "resume.pdf"
    never collide."""
    return f"{PRIVATE_PREFIX}{owner}:{name}"


def display_source(source: str) -> str:
    """The file name a person uploaded, without the private-upload prefix."""
    return source.split(":", 2)[2] if source.startswith(PRIVATE_PREFIX) and source.count(":") >= 2 else source


def query_tokens(text: str) -> list[str]:
    """Words of the question. Hyphenated terms stay whole ("H-1B", "cap-subject", "I-765") so
    they match the documents' exact terms; only letters, digits and hyphens are kept, so user
    input can't inject tsquery syntax."""
    words = _WORD.findall(text)
    return list(dict.fromkeys(w.lower() for w in words if len(w) > 1 or w.isdigit()))


def or_query(text: str) -> str | None:
    """A to_tsquery string matching ANY of the question's words (kept for simple uses)."""
    words = [w for w in query_tokens(text) if "-" not in w]
    return " | ".join(words) if words else None


def _overlap(a: str, b: str) -> int:
    """Length of the longest end of `a` that is also the start of `b`. Neighboring chunks repeat
    each other's edges (the chunk overlap), and that part shouldn't be shown twice."""
    for k in range(min(len(a), len(b), 4000), 19, -1):
        if a.endswith(b[:k]):
            return k
    return 0


def _tail(text: str, n: int) -> str:
    if len(text) <= n:
        return text.strip()
    cut = text[-n:]
    return cut[cut.find(" ") + 1:].strip() if " " in cut else cut.strip()


def _head(text: str, n: int) -> str:
    if len(text) <= n:
        return text.strip()
    cut = text[:n]
    return cut[: cut.rfind(" ")].strip() if " " in cut else cut.strip()


def reciprocal_rank_fusion(ranked: dict[str, list[int]], k: int = 60) -> dict[int, float]:
    """score = sum of 1 / (k + rank) over each list. Uses positions only, so the keyword
    score and the cosine similarity never need to be on the same scale."""
    fused: dict[int, float] = {}
    for ids in ranked.values():
        for rank, cid in enumerate(ids, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


class Retriever:
    def __init__(self, pool: AsyncConnectionPool, embedder: Embedder, reranker: Reranker, settings: Settings):
        self.pool = pool
        self.embedder = embedder
        self.reranker = reranker
        self.s = settings
        self._df: dict[str, int] = {}
        self._df_total = -1

    async def vector_search(self, query: str, limit: int, vec: list[float] | None = None,
                            document_ids: list[int] | None = None,
                            exclude_ids: list[int] | None = None) -> list[tuple[int, float]]:
        if vec is None:
            [vec] = await self.embedder.embed([query], kind="query")
        qvec = np.asarray(vec, dtype=np.float32)
        async with self.pool.connection() as conn:
            if document_ids:
                # Exact scan within the chosen documents. The fast index search finds the nearest
                # chunks overall and filters afterwards, which can return nothing for a 2-chunk
                # document among thousands; "+ 0" stops Postgres from using that index here.
                rows = await (await conn.execute(
                    "SELECT id, 1 - (embedding <=> %s) AS similarity FROM chunks WHERE document_id = ANY(%s) "
                    "ORDER BY (embedding <=> %s) + 0 LIMIT %s", (qvec, document_ids, qvec, limit))).fetchall()
            elif exclude_ids:  # other visitors' private uploads are never searched
                rows = await (await conn.execute(
                    "SELECT id, 1 - (embedding <=> %s) AS similarity FROM chunks "
                    "WHERE NOT (document_id = ANY(%s)) ORDER BY embedding <=> %s LIMIT %s",
                    (qvec, exclude_ids, qvec, limit))).fetchall()
            else:
                rows = await (await conn.execute(
                    "SELECT id, 1 - (embedding <=> %s) AS similarity FROM chunks "
                    "ORDER BY embedding <=> %s LIMIT %s", (qvec, qvec, limit))).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    async def has_chunks(self) -> bool:
        async with self.pool.connection() as conn:
            return (await (await conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)")).fetchone())[0]

    async def _document_frequencies(self, conn) -> tuple[int, dict[str, int]]:
        """How many chunks contain each word (lexeme). Cached, and rebuilt when the number of
        chunks changes, i.e. after an ingest."""
        total = (await (await conn.execute("SELECT count(*) FROM chunks")).fetchone())[0]
        if self._df_total != total:
            rows = await (await conn.execute("SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')")).fetchall()
            self._df, self._df_total = dict(rows), total
        return total, self._df

    async def keyword_search(self, query: str, limit: int, document_ids: list[int] | None = None,
                             exclude_ids: list[int] | None = None) -> list[tuple[int, float]]:
        """BM25-style keyword search. Postgres' own ranking treats every word alike, so "visa"
        (in thousands of chunks) would count as much as "H-1B" (in a few). Here each word's
        match score is weighted by its inverse document frequency, as in BM25: rare, specific
        words decide the ranking."""
        tokens = query_tokens(query)
        if not tokens:
            return []
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT DISTINCT lexeme FROM unnest(%s::text[]) AS t(token), "
                "LATERAL unnest(to_tsvector('english', t.token)) AS v", (tokens,))).fetchall()
            lexemes = [r[0] for r in rows if len(r[0]) > 1 or r[0].isdigit()]  # stopwords are already gone
            if not lexemes:
                return []
            total, df = await self._document_frequencies(conn)
            weights = [math.log(1 + (total - df.get(lx, 0) + 0.5) / (df.get(lx, 0) + 0.5)) for lx in lexemes]
            terms = [f"'{lx.replace(chr(39), chr(39) * 2)}'" for lx in lexemes]  # quoted tsquery literals
            score = " + ".join("ts_rank_cd(tsv, %s::tsquery, 1) * %s" for _ in terms)
            params: list = [x for pair in zip(terms, weights) for x in pair]
            scope = " AND document_id = ANY(%s)" if document_ids else ""
            scope_params: list = [document_ids] if document_ids else []
            if exclude_ids and not document_ids:
                scope += " AND NOT (document_id = ANY(%s))"
                scope_params.append(exclude_ids)
            rows = await (await conn.execute(
                f"SELECT id, {score} AS score FROM chunks WHERE tsv @@ %s::tsquery{scope} "
                f"ORDER BY score DESC, id LIMIT %s", (*params, " | ".join(terms), *scope_params, limit))).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    async def _fetch(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT c.id, c.document_id, d.source, d.title, c.page, c.text, c.section, c.chunk_index, "
                "d.owner IS NOT NULL FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)",
                (ids,))).fetchall()
        return {r[0]: Hit(chunk_id=r[0], document_id=r[1], source=display_source(r[2]), title=r[3], page=r[4],
                          text=r[5], section=r[6], chunk_index=r[7], private=r[8]) for r in rows}

    async def document_overview(self, document_ids: list[int], question: str) -> tuple[list[Hit], str] | None:
        """For questions about specific documents. A small document is returned whole; a broad
        question ("summarize this") about a bigger one gets passages spread evenly across it.
        Returns None when normal search (limited to those documents) is the better fit."""
        async with self.pool.connection() as conn:
            ids = [r[0] for r in await (await conn.execute(
                "SELECT id FROM chunks WHERE document_id = ANY(%s) ORDER BY document_id, chunk_index",
                (document_ids,))).fetchall()]
        if not ids:
            return [], "whole_document"
        if len(ids) <= self.s.whole_doc_chunks:
            picked, mode = ids, "whole_document"
        elif is_broad(question):
            n = self.s.overview_chunks
            step = (len(ids) - 1) / (n - 1)
            picked, mode = sorted({ids[round(i * step)] for i in range(n)}), "overview"
        else:
            return None
        found = await self._fetch(picked)
        return [found[i] for i in picked if i in found], mode

    async def search(self, query: str, top_k: int | None = None, mode: Mode = "hybrid",
                     rerank: bool = True, extra_queries: list[str] | None = None,
                     document_ids: list[int] | None = None, exclude_ids: list[int] | None = None) -> list[Hit]:
        """Search for `query` (plus any rewritten `extra_queries`), fuse every result list with
        RRF, rerank against the original question, and add neighboring context."""
        top_k = top_k or self.s.top_k
        n = max(self.s.candidates, top_k)
        queries = [normalize_query(query)] + [q for q in (extra_queries or []) if q]
        results: dict[str, list[tuple[int, float]]] = {}
        if mode in ("hybrid", "vector"):
            vecs = await self.embedder.embed(queries, kind="query")  # one call for all queries
            for i, (q, v) in enumerate(zip(queries, vecs)):
                results["vector" if i == 0 else f"vector_{i + 1}"] = await self.vector_search(
                    q, n, v, document_ids, exclude_ids)
        if mode in ("hybrid", "keyword"):
            for i, q in enumerate(queries):
                results["keyword" if i == 0 else f"keyword_{i + 1}"] = await self.keyword_search(
                    q, n, document_ids, exclude_ids)
        query = queries[0]

        fused = reciprocal_rank_fusion({name: [cid for cid, _ in r] for name, r in results.items()}, self.s.rrf_k)
        order = sorted(fused, key=lambda cid: fused[cid], reverse=True)

        use_reranker = rerank and self.reranker.name != "none"
        order = order[: max(self.s.rerank_candidates, top_k) if use_reranker else top_k]
        found = await self._fetch(order)

        hits: list[Hit] = []
        for cid in order:
            hit = found.get(cid)
            if hit is None:  # deleted between search and fetch
                continue
            hit.scores["fused"] = fused[cid]
            for name, r in results.items():
                for rank, (rid, score) in enumerate(r, start=1):
                    if rid == cid:
                        hit.scores[name], hit.ranks[name] = score, rank
                        break
            hits.append(hit)

        if use_reranker:
            hits = await self.reranker.rerank(query, hits)
        hits = hits[:top_k]
        await self.add_neighbors(hits)
        return hits

    async def add_neighbors(self, hits: list[Hit]) -> None:
        """Give each source a little of the passage before and after it (same section only).
        A rule often starts in one chunk and finishes in the next; this lets the model see all of it."""
        n = self.s.neighbor_chars
        if n <= 0 or not hits:
            return
        wanted = {(h.document_id, h.chunk_index + d) for h in hits for d in (-1, 1)}
        wanted -= {(h.document_id, h.chunk_index) for h in hits}  # already a source in full
        if not wanted:
            return
        docs, idxs = zip(*wanted)
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT c.document_id, c.chunk_index, c.section, c.text FROM chunks c "
                "JOIN unnest(%s::int[], %s::int[]) AS t(doc, idx) "
                "ON c.document_id = t.doc AND c.chunk_index = t.idx", (list(docs), list(idxs)))).fetchall()
        near = {(r[0], r[1]): (r[2], r[3]) for r in rows}
        for h in hits:
            prev = near.get((h.document_id, h.chunk_index - 1))
            if prev and prev[0] == h.section:
                text = prev[1]
                h.context_before = _tail(text[: len(text) - _overlap(text, h.text)], n)
            nxt = near.get((h.document_id, h.chunk_index + 1))
            if nxt and nxt[0] == h.section:
                text = nxt[1]
                h.context_after = _head(text[_overlap(h.text, text):], n)
