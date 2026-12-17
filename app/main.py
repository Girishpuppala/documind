"""DocuMind API.

POST /chat       talk to Claude, OpenAI or Ollama through one interface (optionally with tools)
POST /ask        answer a question from your documents, with citations
POST /search     see what retrieval finds (no LLM call)
GET/POST/DELETE  /documents  manage the document set
"""

import json
import logging
import secrets
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import ProviderName, Settings, get_settings
from app.costs import with_cost
from app.db import init_db
from app.llm import LLM, ChatRequest, ChatResponse, Embedder, ProviderError, StreamChunk, Usage, build_llms
from app.rag.answer import IDK_ANSWER, build_messages, extract_citations, is_idk, normalize_citations
from app.tracing import Observation, Tracer, usage_fields
from app.rag.ingest import SUPPORTED, ingest_bytes
from app.rag.rerank import build_reranker
from app.rag.query import rewrite_queries
from app.rag.retrieve import Hit, Mode, Retriever
from app.ratelimit import RateLimiter
from app.tools import ToolCall, chat_with_tools

if sys.platform == "win32":  # psycopg's async mode needs the selector event loop on Windows
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

logger = logging.getLogger("documind")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logging.basicConfig(level=s.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    async with httpx.AsyncClient(timeout=httpx.Timeout(s.request_timeout, connect=10.0)) as client:
        pool = await init_db(s)
        embedder = Embedder(client, s)
        app.state.llms = build_llms(client, s)
        app.state.pool = pool
        app.state.embedder = embedder
        app.state.retriever = Retriever(pool, embedder, build_reranker(client, s), s)
        app.state.limiter = RateLimiter(s.rate_limit_per_minute, s.rate_limit_per_day, s.rate_limit_global_per_day)
        app.state.tracer = Tracer(s)
        logger.info("ready: providers=%s embed=%s/%s rerank=%s",
                    [n for n, p in app.state.llms.items() if p.configured], s.embed_provider, s.embed_model,
                    s.rerank_provider)
        try:
            yield
        finally:
            app.state.tracer.shutdown()
            await pool.close()


app = FastAPI(title="DocuMind", version="1.0.0", lifespan=lifespan,
              description="Docs Q&A with hybrid search, reranking and citations.")
bearer = HTTPBearer(auto_error=False)


def require_api_key(creds: HTTPAuthorizationCredentials | None = Depends(bearer),
                    s: Settings = Depends(get_settings)) -> None:
    if s.documind_api_key and (creds is None or not secrets.compare_digest(creds.credentials, s.documind_api_key)):
        raise HTTPException(401, "invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})


def pick_llm(request: Request, provider: str | None, s: Settings) -> LLM:
    return request.app.state.llms[provider or s.default_provider]


def rate_limit(request: Request) -> None:
    """Applied to every endpoint that costs money (model calls and embeddings)."""
    # Behind Render's proxy, uvicorn's --proxy-headers puts the visitor's IP in request.client.
    visitor = request.client.host if request.client else "unknown"
    blocked = request.app.state.limiter.hit(visitor)
    if blocked:
        retry_after, reason = blocked
        raise HTTPException(429, f"{reason} Try again in {retry_after} seconds.",
                            headers={"Retry-After": str(retry_after)})


def require_uploads(s: Settings = Depends(get_settings)) -> None:
    if not s.uploads_enabled:
        raise HTTPException(403, "Uploading and deleting documents is turned off on this server.")


@app.exception_handler(ProviderError)
async def provider_error_handler(_: Request, e: ProviderError):
    if e.status_code == 429:  # the model provider's own limit (e.g. a free tier), not DocuMind's
        return JSONResponse(status_code=429, headers={"Retry-After": "30"}, content={"error": {
            "provider": e.provider, "message": "The model is busy right now (its usage limit was reached). "
                                               "Please try again in a minute.", "detail": e.message}})
    return JSONResponse(status_code=e.status_code, content={"error": {"provider": e.provider, "message": e.message}})


def sse(data: dict | BaseModel) -> str:
    body = data.model_dump_json(exclude_none=True) if isinstance(data, BaseModel) else json.dumps(data)
    return f"data: {body}\n\n"


async def start_stream(gen: AsyncIterator[StreamChunk]) -> tuple[StreamChunk, AsyncIterator[StreamChunk]]:
    """Get the first chunk before sending headers, so setup errors (missing key, unknown model)
    come back as a real HTTP status instead of a stream that dies right away."""
    first = await anext(gen)
    return first, gen


# ---------------------------------------------------------------------------
# Health + providers
# ---------------------------------------------------------------------------


@app.get("/health")
async def health(request: Request) -> dict:
    async with request.app.state.pool.connection() as conn:
        chunks = (await (await conn.execute("SELECT count(*) FROM chunks")).fetchone())[0]
    return {"status": "ok", "chunks": chunks, "uploads_enabled": get_settings().uploads_enabled}


class ProviderInfo(BaseModel):
    name: ProviderName
    configured: bool
    default_model: str


@app.get("/providers", response_model=list[ProviderInfo], dependencies=[Depends(require_api_key)])
async def providers(request: Request):
    return [ProviderInfo(name=n, configured=p.configured, default_model=p.default_model)
            for n, p in request.app.state.llms.items()]


# ---------------------------------------------------------------------------
# /chat
# ---------------------------------------------------------------------------


class ChatAPIRequest(ChatRequest):
    use_tools: bool = Field(False, description="Let the model call the calculator and get_current_date tools")


class ChatAPIResponse(ChatResponse):
    tool_calls: list[ToolCall] = Field([], description="Tools the model called, in order, with their results")


@app.post("/chat", response_model=ChatAPIResponse, dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def chat(req: ChatAPIRequest, request: Request, s: Settings = Depends(get_settings)):
    llm = pick_llm(request, req.provider, s)
    if req.use_tools:
        if req.stream:
            raise HTTPException(400, "stream=true isn't supported together with use_tools=true")
        resp, calls = await chat_with_tools(llm, req)
        logger.info("chat+tools provider=%s tools=%s", llm.name, [c.name for c in calls])
        return ChatAPIResponse(**resp.model_dump(exclude={"usage"}), tool_calls=calls,
                               usage=with_cost(llm.name, resp.model, resp.usage, s))
    if not req.stream:
        resp = await llm.chat(req)
        return ChatAPIResponse(**resp.model_dump(exclude={"usage"}),
                               usage=with_cost(llm.name, resp.model, resp.usage, s))
    first, gen = await start_stream(llm.stream(req))
    model = req.model or llm.default_model

    def priced(chunk: StreamChunk) -> StreamChunk:
        if chunk.done:
            chunk.usage = with_cost(llm.name, model, chunk.usage, s)
        return chunk

    async def events() -> AsyncIterator[str]:
        try:
            yield sse(priced(first))
            async for chunk in gen:
                yield sse(priced(chunk))
        except ProviderError as e:
            yield f"event: error\ndata: {json.dumps({'error': {'provider': e.provider, 'message': e.message}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# /search and /ask
# ---------------------------------------------------------------------------


class Source(BaseModel):
    number: int
    chunk_id: int
    document_id: int
    source: str
    title: str
    page: int | None
    section: str | None = None
    text: str
    context_before: str = ""
    context_after: str = ""
    scores: dict[str, float] = {}


def to_sources(hits: list[Hit]) -> list[Source]:
    return [Source(number=i, chunk_id=h.chunk_id, document_id=h.document_id, source=h.source, title=h.title,
                   page=h.page, section=h.section, text=h.text, context_before=h.context_before,
                   context_after=h.context_after, scores={k: round(v, 5) for k, v in h.scores.items()})
            for i, h in enumerate(hits, start=1)]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=50)
    mode: Mode = "hybrid"
    rerank: bool = False  # off by default: it lowered accuracy on the USCIS evals
    document_ids: list[int] | None = Field(None, description="Only search these documents (default: all)")


@app.post("/search", response_model=list[Source], dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def search(req: SearchRequest, request: Request):
    hits = await request.app.state.retriever.search(req.query, req.top_k, req.mode, req.rerank,
                                                     document_ids=req.document_ids or None)
    return to_sources(hits)


def done_event(done: dict) -> dict:
    """The final SSE event of a streamed /ask: citations, usage and timing."""
    return {"type": "done", "citations": [c.model_dump() for c in done["citations"]],
            "invalid_citations": done["invalid_citations"], "idk": done["idk"], "truncated": done["truncated"],
            "usage": done["usage"].model_dump(), "latency": done["latency"].model_dump()}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    provider: ProviderName | None = None
    model: str | None = None
    top_k: int | None = Field(None, ge=1, le=20, description="Number of sources given to the model")
    mode: Mode = "hybrid"
    rerank: bool = False  # off by default: it lowered accuracy on the USCIS evals
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, gt=0)
    stream: bool = False
    document_ids: list[int] | None = Field(None, description="Only answer from these documents (default: all)")


class Latency(BaseModel):
    retrieval_ms: int
    generation_ms: int
    total_ms: int


class AskResponse(BaseModel):
    answer: str
    idk: bool = Field(description="True when the answer says the documents don't cover the question")
    citations: list[Source] = Field(description="Sources the answer actually cites, in order of first use")
    sources: list[Source] = Field(description="Every source given to the model")
    invalid_citations: list[int] = Field(description="Cited numbers that matched no source (a warning sign)")
    truncated: bool = Field(False, description="True when the answer hit the length limit and was cut off")
    provider: ProviderName
    model: str
    usage: Usage
    latency: Latency
    retrieval: dict


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key), Depends(rate_limit)],
          responses={200: {"content": {"text/event-stream": {}}, "description": "JSON, or SSE when stream=true"}})
async def ask(req: AskRequest, request: Request, s: Settings = Depends(get_settings)):
    t0 = time.perf_counter()
    llm = pick_llm(request, req.provider, s)
    llm.ensure_configured()
    retriever: Retriever = request.app.state.retriever
    queries, rewrite_usage, rewrite_model = [], Usage(), None
    doc_ids = req.document_ids or None
    trace = request.app.state.tracer.trace(
        "ask", input={"question": req.question, "document_ids": doc_ids},
        metadata={"provider": llm.name, "mode": req.mode, "rerank": req.rerank, "stream": req.stream})
    # Asking about specific documents: small ones are read whole, broad questions get an overview.
    plan = await retriever.document_overview(doc_ids, req.question) if doc_ids else None
    if plan is not None:
        hits, scope = plan
    else:
        scope = "search"
        if s.query_rewrite and await retriever.has_chunks():  # nothing loaded: nothing to search for
            rw = trace.child("query-rewrite", "generation", input=req.question)
            queries, rewrite_usage, rewrite_model = await rewrite_queries(llm, req.question, s)
            rw.end(output=queries, model=rewrite_model,
                   **usage_fields(with_cost(llm.name, rewrite_model, rewrite_usage, s)))
        found = trace.child("retrieval", "retriever", input={"queries": [req.question, *queries]})
        hits = await retriever.search(req.question, req.top_k, req.mode, req.rerank, extra_queries=queries,
                                      document_ids=doc_ids)
        found.end(output=[{"page": h.page, "section": h.section, "source": h.source} for h in hits])
    t1 = time.perf_counter()
    sources = to_sources(hits)
    retrieval_info = {"mode": req.mode, "reranker": retriever.reranker.name if req.rerank else "none",
                      "top_k": req.top_k or s.top_k, "search_queries": queries, "scope": scope,
                      "document_ids": doc_ids}
    titles = ", ".join(dict.fromkeys(h.title for h in hits))
    note = {"whole_document": f"The sources below are the complete text of: {titles}.",
            "overview": f"The sources below are passages spread across the whole of: {titles}. "
                        "They are a sample, not the full text."}.get(scope, "")
    chat_req = ChatRequest(provider=llm.name, model=req.model, messages=build_messages(req.question, hits, note),
                           temperature=req.temperature, max_tokens=req.max_tokens or s.answer_max_tokens)

    answer_obs = Observation()  # the answer call's trace step, started just before the model is called

    def start_answer() -> None:
        nonlocal answer_obs
        answer_obs = trace.child("answer", "generation", input=[m.model_dump() for m in chat_req.messages],
                                 model=req.model or llm.default_model,
                                 model_parameters={"max_tokens": chat_req.max_tokens})

    def failed(e: ProviderError) -> None:
        answer_obs.fail(e.message)
        trace.fail(f"{e.provider}: {e.message}")

    def finish(answer: str, usage: Usage, model: str, t2: float, finish_reason: str | None = None) -> dict:
        answer = normalize_citations(answer)
        # No sources means no answer call, so only the query rewrite (if any) was spent.
        usage = with_cost(llm.name, model, usage, s) if sources else Usage(input_tokens=0, output_tokens=0,
                                                                           cost_usd=0.0)
        answer_obs.end(output=answer, model=model, **usage_fields(usage))
        if rewrite_model and rewrite_usage.input_tokens is not None:
            extra = with_cost(llm.name, rewrite_model, rewrite_usage, s)
            usage = Usage(input_tokens=(usage.input_tokens or 0) + (extra.input_tokens or 0),
                          output_tokens=(usage.output_tokens or 0) + (extra.output_tokens or 0),
                          cost_usd=None if usage.cost_usd is None or extra.cost_usd is None
                          else round(usage.cost_usd + extra.cost_usd, 6))
        valid, invalid = extract_citations(answer, len(sources))
        latency = Latency(retrieval_ms=round((t1 - t0) * 1000), generation_ms=round((t2 - t1) * 1000),
                          total_ms=round((t2 - t0) * 1000))
        logger.info("ask provider=%s model=%s sources=%d cited=%s tokens_in=%s tokens_out=%s cost_usd=%s "
                    "latency_ms=%s", llm.name, model, len(sources), valid, usage.input_tokens,
                    usage.output_tokens, usage.cost_usd, latency.total_ms)
        idk = is_idk(answer, len(valid)) or not sources
        trace.end(output={"answer": answer, "idk": idk, "cited_pages": [sources[n - 1].page for n in valid]},
                  metadata={"cost_usd": usage.cost_usd, "input_tokens": usage.input_tokens,
                            "output_tokens": usage.output_tokens, "latency_ms": latency.model_dump(),
                            "scope": scope, "truncated": finish_reason in ("max_tokens", "length")})
        return {"citations": [sources[n - 1] for n in valid], "invalid_citations": invalid,
                "idk": idk, "usage": usage, "latency": latency,
                "truncated": finish_reason in ("max_tokens", "length")}

    # Nothing indexed matched: don't spend tokens, just say so.
    if not hits:
        model = req.model or llm.default_model
        if req.stream:
            async def empty() -> AsyncIterator[str]:
                yield sse({"type": "sources", "sources": []})
                yield sse({"type": "delta", "delta": IDK_ANSWER})
                yield sse(done_event(finish(IDK_ANSWER, Usage(), model, time.perf_counter())))
                yield "data: [DONE]\n\n"
            return StreamingResponse(empty(), media_type="text/event-stream")
        return AskResponse(answer=IDK_ANSWER, sources=[], provider=llm.name, model=model, retrieval=retrieval_info,
                           **finish(IDK_ANSWER, Usage(), model, time.perf_counter()))

    start_answer()
    if not req.stream:
        try:
            resp = await llm.chat(chat_req)
        except ProviderError as e:
            failed(e)
            raise
        return AskResponse(answer=normalize_citations(resp.content), sources=sources, provider=llm.name,
                           model=resp.model,
                           retrieval=retrieval_info,
                           **finish(resp.content, resp.usage, resp.model, time.perf_counter(), resp.finish_reason))

    try:
        first, gen = await start_stream(llm.stream(chat_req))
    except ProviderError as e:
        failed(e)
        raise

    async def events() -> AsyncIterator[str]:
        parts: list[str] = []
        usage = Usage()
        reason: str | None = None
        yield sse({"type": "sources", "sources": [x.model_dump() for x in sources], "retrieval": retrieval_info})
        try:
            chunk = first
            while True:
                if chunk.delta:
                    parts.append(chunk.delta)
                    yield sse({"type": "delta", "delta": chunk.delta})
                if chunk.done:
                    usage = chunk.usage or usage
                    reason = chunk.finish_reason
                    break
                chunk = await anext(gen)
        except ProviderError as e:
            failed(e)
            yield sse({"type": "error", "error": {"provider": e.provider, "message": e.message}})
            yield "data: [DONE]\n\n"
            return
        yield sse(done_event(finish("".join(parts), usage, req.model or llm.default_model, time.perf_counter(),
                                    reason)))
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# /documents
# ---------------------------------------------------------------------------


class DocumentInfo(BaseModel):
    id: int
    source: str
    title: str
    chunks: int
    created_at: str


@app.get("/documents", response_model=list[DocumentInfo], dependencies=[Depends(require_api_key)])
async def list_documents(request: Request):
    async with request.app.state.pool.connection() as conn:
        rows = await (await conn.execute(
            "SELECT id, source, title, chunk_count, created_at FROM documents ORDER BY source")).fetchall()
    return [DocumentInfo(id=r[0], source=r[1], title=r[2], chunks=r[3], created_at=r[4].isoformat()) for r in rows]


class UploadResult(BaseModel):
    file: str
    status: Literal["added", "updated", "unchanged", "failed"]
    document_id: int | None = None
    chunks: int | None = None
    error: str | None = None


@app.post("/documents", response_model=list[UploadResult],
          dependencies=[Depends(require_api_key), Depends(require_uploads), Depends(rate_limit)])
async def upload_documents(request: Request, files: list[UploadFile] = File(...),
                           s: Settings = Depends(get_settings)):
    results: list[UploadResult] = []
    for f in files:
        name = f.filename or "upload.txt"
        data = await f.read(s.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > s.max_upload_mb * 1024 * 1024:
            results.append(UploadResult(file=name, status="failed", error=f"larger than {s.max_upload_mb} MB"))
            continue
        try:
            r = await ingest_bytes(request.app.state.pool, request.app.state.embedder, s, name, data)
            results.append(UploadResult(file=name, status=r.status, document_id=r.document_id, chunks=r.chunks))
        except ProviderError:
            raise  # embedding service down: a clear HTTP error beats a per-file failure
        except Exception as e:
            results.append(UploadResult(file=name, status="failed", error=str(e)))
    if results and all(r.status == "failed" for r in results):
        raise HTTPException(400, {"message": f"no files ingested. Supported: {', '.join(sorted(SUPPORTED))}",
                                  "results": [r.model_dump() for r in results]})
    return results


@app.delete("/documents/{document_id}", dependencies=[Depends(require_api_key), Depends(require_uploads)])
async def delete_document(document_id: int, request: Request) -> dict:
    async with request.app.state.pool.connection() as conn:
        cur = await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    if cur.rowcount == 0:
        raise HTTPException(404, "document not found")
    return {"deleted": document_id}
