"""Hybrid retrieval: vector search + keyword (full-text) search, merged with Reciprocal Rank
Fusion, then optionally reranked."""

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.llm import Embedder
from app.rag.rerank import Reranker

Mode = Literal["hybrid", "vector", "keyword"]
_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    source: str
    title: str
    page: int | None
    text: str
    scores: dict[str, float] = field(default_factory=dict)  # vector, keyword, fused, rerank
    ranks: dict[str, int] = field(default_factory=dict)  # position in each result list


def or_query(text: str) -> str | None:
    """Build a to_tsquery string that matches ANY of the question's words.
    Postgres' websearch_to_tsquery requires ALL words, which misses too much for questions
    like "how long is the refund window?". Only alphanumeric words are used, so user input
    can't inject tsquery syntax."""
    words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text) if len(w) > 1 or w.isdigit()))
    return " | ".join(words) if words else None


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

    async def vector_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        [vec] = await self.embedder.embed([query], kind="query")
        qvec = np.asarray(vec, dtype=np.float32)
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT id, 1 - (embedding <=> %s) AS similarity FROM chunks "
                "ORDER BY embedding <=> %s LIMIT %s", (qvec, qvec, limit))).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    async def keyword_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        q = or_query(query)
        if q is None:
            return []
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT id, ts_rank_cd(tsv, query) AS rank "
                "FROM chunks, to_tsquery('english', %s) AS query "
                "WHERE tsv @@ query ORDER BY rank DESC, id LIMIT %s", (q, limit))).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    async def _fetch(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT c.id, c.document_id, d.source, d.title, c.page, c.text "
                "FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)", (ids,))).fetchall()
        return {r[0]: Hit(*r) for r in rows}

    async def search(self, query: str, top_k: int | None = None, mode: Mode = "hybrid",
                     rerank: bool = True) -> list[Hit]:
        top_k = top_k or self.s.top_k
        n = max(self.s.candidates, top_k)
        results: dict[str, list[tuple[int, float]]] = {}
        if mode in ("hybrid", "vector"):
            results["vector"] = await self.vector_search(query, n)
        if mode in ("hybrid", "keyword"):
            results["keyword"] = await self.keyword_search(query, n)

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
        return hits[:top_k]
