"""Rerankers re-score the fused candidates by reading the question and each passage together.

- flashrank: a small cross-encoder that runs on CPU, free. The model (~30 MB) downloads once
  from Hugging Face on first use and is cached in FLASHRANK_CACHE_DIR.
- cohere: Cohere's Rerank API (needs COHERE_API_KEY, paid per search).
- none: keep the fused order.
"""

import asyncio
import logging
from typing import TYPE_CHECKING

import httpx

from app.config import Settings
from app.llm import ProviderError

if TYPE_CHECKING:
    from app.rag.retrieve import Hit

logger = logging.getLogger("documind.rerank")


class Reranker:
    name = "none"

    async def rerank(self, query: str, hits: list["Hit"]) -> list["Hit"]:
        return hits


class FlashRankReranker(Reranker):
    name = "flashrank"

    def __init__(self, model_name: str, cache_dir: str):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._ranker = None
        self._lock = asyncio.Lock()

    def _load(self):
        from flashrank import Ranker  # imported lazily: only needed for this reranker

        return Ranker(model_name=self.model_name, cache_dir=self.cache_dir)

    async def _get_ranker(self):
        async with self._lock:
            if self._ranker is None:
                logger.info("loading reranker model %s (downloads on first use)", self.model_name)
                try:
                    self._ranker = await asyncio.to_thread(self._load)
                except Exception as e:
                    raise ProviderError("flashrank", f"could not load reranker model '{self.model_name}': {e}. "
                                        "Check the internet connection, or set RERANK_PROVIDER=none.", 503) from e
            return self._ranker

    async def rerank(self, query: str, hits: list["Hit"]) -> list["Hit"]:
        if not hits:
            return hits
        from flashrank import RerankRequest

        ranker = await self._get_ranker()
        passages = [{"id": i, "text": h.text} for i, h in enumerate(hits)]
        results = await asyncio.to_thread(ranker.rerank, RerankRequest(query=query, passages=passages))
        for r in results:
            hits[r["id"]].scores["rerank"] = float(r["score"])
        return sorted(hits, key=lambda h: h.scores.get("rerank", float("-inf")), reverse=True)


class CohereReranker(Reranker):
    name = "cohere"

    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.s = settings

    async def rerank(self, query: str, hits: list["Hit"]) -> list["Hit"]:
        if not hits:
            return hits
        if not self.s.cohere_api_key:
            raise ProviderError("cohere", "RERANK_PROVIDER=cohere needs COHERE_API_KEY", 503)
        url = self.s.cohere_base_url.rstrip("/") + "/v2/rerank"
        payload = {"model": self.s.cohere_rerank_model, "query": query,
                   "documents": [h.text for h in hits], "top_n": len(hits)}
        try:
            resp = await self.client.post(url, json=payload,
                                          headers={"Authorization": f"Bearer {self.s.cohere_api_key}"})
        except httpx.HTTPError as e:
            raise ProviderError("cohere", f"could not reach Cohere: {e}") from e
        if resp.status_code >= 400:
            raise ProviderError("cohere", f"rerank failed ({resp.status_code}): {resp.text[:300]}",
                                resp.status_code if resp.status_code in (400, 401, 429) else 502)
        for r in resp.json()["results"]:
            hits[r["index"]].scores["rerank"] = float(r["relevance_score"])
        return sorted(hits, key=lambda h: h.scores.get("rerank", float("-inf")), reverse=True)


def build_reranker(client: httpx.AsyncClient, settings: Settings) -> Reranker:
    if settings.rerank_provider == "flashrank":
        return FlashRankReranker(settings.flashrank_model, settings.flashrank_cache_dir)
    if settings.rerank_provider == "cohere":
        return CohereReranker(client, settings)
    return Reranker()
