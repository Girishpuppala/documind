"""DocuMind API.

POST /chat       talk to Claude, OpenAI or Ollama through one interface (optionally with tools)
POST /ask        answer a question from your documents, with citations
POST /search     see what retrieval finds (no LLM call)
GET/POST/DELETE  /documents  manage the document set
"""

import asyncio
import json
import logging
import re
import secrets
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import ProviderName, Settings, get_settings
from app.costs import with_cost
from app.db import init_db
from app.llm import LLM, ChatRequest, ChatResponse, Embedder, ProviderError, StreamChunk, Usage, build_llms
from app.rag.answer import IDK_ANSWER, build_messages, extract_citations, is_idk, normalize_citations
from app.tracing import Observation, Tracer, usage_fields
from app.web import web_answer
from app.verify import Verification, verify_answer
from app.timeline import as_dicts, opt_timeline
from app.rag.ingest import SUPPORTED, ingest_bytes
from app.rag.rerank import build_reranker
from app.rag.query import rewrite_queries
from app.rag.retrieve import Hit, Mode, Retriever, display_source, private_source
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
        app.state.web_limiter = RateLimiter(0, 0, s.web_search_per_day)
        cleaner = asyncio.create_task(delete_expired_loop(pool)) if s.uploads_private else None
        logger.info("ready: providers=%s embed=%s/%s rerank=%s",
                    [n for n, p in app.state.llms.items() if p.configured], s.embed_provider, s.embed_model,
                    s.rerank_provider)
        try:
            yield
        finally:
            if cleaner:
                cleaner.cancel()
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


async def delete_expired(pool) -> int:
    """Delete private uploads whose time is up (their chunks go with them)."""
    async with pool.connection() as conn:
        cur = await conn.execute("DELETE FROM documents WHERE expires_at IS NOT NULL AND expires_at < now()")
    if cur.rowcount:
        logger.info("deleted %d expired private upload(s)", cur.rowcount)
    return cur.rowcount


async def delete_expired_loop(pool, every_seconds: int = 600) -> None:
    while True:
        try:
            await delete_expired(pool)
        except Exception as e:  # noqa: BLE001 - keep cleaning on the next round
            logger.warning("cleaning up expired uploads failed: %s", e)
        await asyncio.sleep(every_seconds)


_SESSION = re.compile(r"[A-Za-z0-9_-]{16,128}")


def visitor_session(x_documind_session: str | None = Header(None)) -> str | None:
    """The visitor's private-session id (sent by the UI as X-DocuMind-Session): a random token
    that only their browser session knows. Anything else is ignored."""
    return x_documind_session if x_documind_session and _SESSION.fullmatch(x_documind_session) else None


async def access(request: Request, session: str | None, document_ids: list[int] | None) -> list[int]:
    """Which documents this visitor may not search (other people's private uploads), after
    checking that any documents they asked about are ones they can see."""
    async with request.app.state.pool.connection() as conn:
        rows = await (await conn.execute(
            "SELECT id FROM documents WHERE owner IS NOT NULL AND owner IS DISTINCT FROM %s "
            "OR (expires_at IS NOT NULL AND expires_at < now())", (session,))).fetchall()
    hidden = [r[0] for r in rows]
    if document_ids and set(document_ids) & set(hidden):
        raise HTTPException(404, "document not found")
    return hidden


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
    s = get_settings()
    web = s.web_search and request.app.state.llms["anthropic"].configured
    async with request.app.state.pool.connection() as conn:
        # With private uploads, count only the shared library: visitors' files are nobody else's business
        sql = ("SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.owner IS NULL"
               if s.uploads_private else "SELECT count(*) FROM chunks")
        chunks = (await (await conn.execute(sql)).fetchone())[0]
    info = {"status": "ok", "chunks": chunks, "uploads_enabled": s.uploads_enabled, "uploads_private": s.uploads_private,
            "web_search": web, "verify_default": s.verify_answers and request.app.state.llms["anthropic"].configured,
            "auto": request.app.state.llms["anthropic"].configured and request.app.state.llms[s.auto_first].configured}
    if s.uploads_private:
        info["private_uploads"] = {"max_mb": s.private_upload_max_mb, "max_files": s.private_uploads_per_session,
                                   "max_pages": s.private_upload_max_chunks * 3 // 5,
                                   "ttl_hours": s.private_upload_ttl_hours}
    return info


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
async def search(req: SearchRequest, request: Request, session: str | None = Depends(visitor_session)):
    hidden = await access(request, session, req.document_ids)
    hits = await request.app.state.retriever.search(req.query, req.top_k, req.mode, req.rerank,
                                                     document_ids=req.document_ids or None, exclude_ids=hidden)
    return to_sources(hits)


def done_event(done: dict) -> dict:
    """The final SSE event of a streamed /ask: citations, usage, timing, and the self-check and route."""
    return {"type": "done", "citations": [c.model_dump() for c in done["citations"]],
            "invalid_citations": done["invalid_citations"], "idk": done["idk"], "truncated": done["truncated"],
            "usage": done["usage"].model_dump(), "latency": done["latency"].model_dump(),
            "verification": done.get("verification"), "route": done.get("route")}


def add_usage(*parts: Usage) -> Usage:
    """Total tokens and cost over several model calls (cost unknown if any part's is)."""
    if not parts:
        return Usage()
    costs = [p.cost_usd for p in parts]
    return Usage(input_tokens=sum(p.input_tokens or 0 for p in parts),
                 output_tokens=sum(p.output_tokens or 0 for p in parts),
                 cost_usd=None if any(c is None for c in costs) else round(sum(costs), 6))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    provider: ProviderName | Literal["auto"] | None = Field(
        None, description='A provider, or "auto": a free model first, checked, and a stronger one only if needed')
    model: str | None = None
    top_k: int | None = Field(None, ge=1, le=20, description="Number of sources given to the model")
    mode: Mode = "hybrid"
    rerank: bool = False  # off by default: it lowered accuracy on the USCIS evals
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, gt=0)
    stream: bool = False
    document_ids: list[int] | None = Field(None, description="Only answer from these documents (default: all)")
    verify: bool | None = Field(None, description="Check the answer against its sources (default: VERIFY_ANSWERS)")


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
    verification: dict | None = Field(None, description="The self-check: unsupported sentences, missing conditions")
    route: dict | None = Field(None, description='With provider "auto": which model answered, and why')


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key), Depends(rate_limit)],
          responses={200: {"content": {"text/event-stream": {}}, "description": "JSON, or SSE when stream=true"}})
async def ask(req: AskRequest, request: Request, s: Settings = Depends(get_settings),
              session: str | None = Depends(visitor_session)):
    t0 = time.perf_counter()
    llms = request.app.state.llms
    checker = llms["anthropic"]  # the self-check runs on Claude (VERIFY_MODEL)
    auto = req.provider == "auto"
    if auto:
        fallback = llms[s.auto_fallback]
        if not fallback.configured or not checker.configured:
            raise HTTPException(400, f'"auto" needs {s.auto_fallback} and Claude (for the check) to be set up.')
        first = llms[s.auto_first] if llms[s.auto_first].configured else fallback
        llm = first
    else:
        llm = pick_llm(request, req.provider, s)
    llm.ensure_configured()
    verify_on = checker.configured and (auto or (req.verify if req.verify is not None else s.verify_answers))
    # Auto rewrites the question with the fallback (Claude Haiku): a busy free tier mustn't quietly turn
    # the rewrite off and weaken the search for the model that ends up answering.
    rewriter = fallback if auto else llm
    retriever: Retriever = request.app.state.retriever
    queries, rewrite_usage, rewrite_model = [], Usage(), None
    doc_ids = req.document_ids or None
    hidden = await access(request, session, doc_ids)  # other visitors' private uploads
    trace = request.app.state.tracer.trace(
        "ask", input={"question": req.question, "document_ids": doc_ids},
        metadata={"provider": "auto" if auto else llm.name, "mode": req.mode, "rerank": req.rerank,
                  "stream": req.stream})
    # Asking about specific documents: small ones are read whole, broad questions get an overview.
    plan = await retriever.document_overview(doc_ids, req.question) if doc_ids else None
    if plan is not None:
        hits, scope = plan
    else:
        scope = "search"
        if s.query_rewrite and await retriever.has_chunks():  # nothing loaded: nothing to search for
            rw = trace.child("query-rewrite", "generation", input=req.question)
            queries, rewrite_usage, rewrite_model = await rewrite_queries(rewriter, req.question, s)
            rw.end(output=queries, model=rewrite_model,
                   **usage_fields(with_cost(rewriter.name, rewrite_model, rewrite_usage, s)))
        found = trace.child("retrieval", "retriever", input={"queries": [req.question, *queries]})
        hits = await retriever.search(req.question, req.top_k, req.mode, req.rerank, extra_queries=queries,
                                      document_ids=doc_ids, exclude_ids=hidden)
        found.end(output=[{"page": h.page, "section": h.section, "source": h.source} if not h.private
                          else {"private_upload": True} for h in hits])
    t1 = time.perf_counter()
    # A visitor's own (private) file: keep its text, and answers drawn from it, out of traces
    private = any(h.private for h in hits)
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
        prompt = "[omitted: private upload]" if private else [m.model_dump() for m in chat_req.messages]
        answer_obs = trace.child("answer", "generation", input=prompt,
                                 model=req.model or llm.default_model,
                                 model_parameters={"max_tokens": chat_req.max_tokens})

    def failed(e: ProviderError) -> None:
        answer_obs.fail(e.message)
        trace.fail(f"{e.provider}: {e.message}")

    def finish(answer: str, usage: Usage, model: str, t2: float, finish_reason: str | None = None, *,
               priced: bool = False, extra: list[Usage] = (), provider: str | None = None) -> dict:
        """`priced`: usage already has its cost (the auto route adds up several models). `extra`: other
        calls to add in, already priced (the self-check)."""
        answer = normalize_citations(answer)
        # No sources means no answer call, so only the query rewrite (if any) was spent.
        if not sources:
            usage = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)
        elif not priced:
            usage = with_cost(provider or llm.name, model, usage, s)
        answer_obs.end(output="[omitted: private upload]" if private else answer, model=model, **usage_fields(usage))
        if rewrite_model and rewrite_usage.input_tokens is not None:
            extra = [with_cost(rewriter.name, rewrite_model, rewrite_usage, s), *extra]
        usage = add_usage(usage, *extra)
        valid, invalid = extract_citations(answer, len(sources))
        latency = Latency(retrieval_ms=round((t1 - t0) * 1000), generation_ms=round((t2 - t1) * 1000),
                          total_ms=round((t2 - t0) * 1000))
        logger.info("ask provider=%s model=%s sources=%d cited=%s tokens_in=%s tokens_out=%s cost_usd=%s "
                    "latency_ms=%s", provider or llm.name, model, len(sources), valid, usage.input_tokens,
                    usage.output_tokens, usage.cost_usd, latency.total_ms)
        idk = is_idk(answer, len(valid)) or not sources
        trace.end(output={"answer": "[omitted: private upload]" if private else answer, "idk": idk, "cited_pages": [sources[n - 1].page for n in valid]},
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

    async def check(answer: str) -> Verification | None:
        """The self-check, when it's on. Traced as its own step."""
        if not verify_on:
            return None
        obs = trace.child("check", "generation", input="[omitted: private upload]" if private else answer)
        v = await verify_answer(checker, req.question, hits, answer, s)
        obs.end(output={"ok": v.ok, "unsupported": len(v.unsupported),
                        "missing": len(v.missing) if private else v.missing, "error": v.error},
                model=v.model, **usage_fields(v.usage))
        return v

    async def answer_auto() -> tuple[dict, str]:
        """Free model first; keep its answer if the check passes, otherwise ask the stronger model."""
        steps: list[dict] = []
        spent: list[Usage] = []
        reason = ""
        try:
            r1 = await first.chat(chat_req)
            text = normalize_citations(r1.content)
            spent.append(with_cost(first.name, r1.model, r1.usage, s))
            v1 = await check(text)
            if v1 and v1.checked:
                spent.append(v1.usage)
            steps.append({"provider": first.name, "model": r1.model,
                          "check": "not checked" if not (v1 and v1.checked) else "passed" if v1.ok else "failed"})
            if first is fallback or v1 is None or v1.ok or not v1.checked:
                # Passed, or the check itself didn't work (then keep the answer rather than pay twice)
                return {"answer": text, "usage": add_usage(*spent), "model": r1.model, "provider": first.name,
                        "reason": r1.finish_reason, "verification": v1,
                        "route": {"strategy": "auto", "escalated": False, "steps": steps}}, text
            reason = ("its answer missed a condition the sources state" if v1.missing else
                      "a sentence wasn't supported by the sources")
        except ProviderError as e:
            reason = "the free model was busy" if e.status_code == 429 else f"the free model failed ({e.message[:80]})"
            steps.append({"provider": first.name, "error": reason})
        r2 = await fallback.chat(chat_req.model_copy(update={"provider": fallback.name, "model": None}))
        text = normalize_citations(r2.content)
        spent.append(with_cost(fallback.name, r2.model, r2.usage, s))
        v2 = await check(text)
        if v2 and v2.checked:
            spent.append(v2.usage)
        steps.append({"provider": fallback.name, "model": r2.model,
                      "check": "not checked" if not (v2 and v2.checked) else "passed" if v2.ok else "flagged"})
        return {"answer": text, "usage": add_usage(*spent), "model": r2.model, "provider": fallback.name,
                "reason": r2.finish_reason, "verification": v2,
                "route": {"strategy": "auto", "escalated": True, "why": reason, "steps": steps}}, text

    def extras(done: dict, v: Verification | None, route: dict | None) -> dict:
        done["verification"] = v.as_dict() if v else None
        done["route"] = route
        return done

    start_answer()
    if auto:
        async def run_auto() -> tuple[dict, dict]:
            try:
                out, text = await answer_auto()
            except ProviderError as e:
                failed(e)
                raise
            done = finish(text, out["usage"], out["model"], time.perf_counter(), out["reason"], priced=True,
                          provider=out["provider"])
            return out, extras(done, out["verification"], out["route"])

        if not req.stream:
            out, done = await run_auto()
            return AskResponse(answer=out["answer"], sources=sources, provider=out["provider"], model=out["model"],
                               retrieval=retrieval_info, **done)

        async def auto_events() -> AsyncIterator[str]:
            yield sse({"type": "sources", "sources": [x.model_dump() for x in sources], "retrieval": retrieval_info})
            try:
                out, done = await run_auto()
            except ProviderError as e:
                yield sse({"type": "error", "error": {"provider": e.provider, "message": e.message}})
                yield "data: [DONE]\n\n"
                return
            yield sse({"type": "delta", "delta": out["answer"]})
            yield sse(done_event(done) | {"provider": out["provider"], "model": out["model"]})
            yield "data: [DONE]\n\n"

        return StreamingResponse(auto_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    if not req.stream:
        try:
            resp = await llm.chat(chat_req)
        except ProviderError as e:
            failed(e)
            raise
        text = normalize_citations(resp.content)
        v = await check(text)
        done = finish(resp.content, resp.usage, resp.model, time.perf_counter(), resp.finish_reason,
                      extra=[v.usage] if v and v.checked else [])
        return AskResponse(answer=text, sources=sources, provider=llm.name, model=resp.model,
                           retrieval=retrieval_info, **extras(done, v, None))

    try:
        first_chunk, gen = await start_stream(llm.stream(chat_req))
    except ProviderError as e:
        failed(e)
        raise

    async def events() -> AsyncIterator[str]:
        parts: list[str] = []
        usage = Usage()
        reason: str | None = None
        yield sse({"type": "sources", "sources": [x.model_dump() for x in sources], "retrieval": retrieval_info})
        try:
            chunk = first_chunk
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
        text = "".join(parts)
        v = await check(normalize_citations(text))  # after the answer has streamed: flags arrive with "done"
        done = finish(text, usage, req.model or llm.default_model, time.perf_counter(), reason,
                      extra=[v.usage] if v and v.checked else [])
        yield sse(done_event(extras(done, v, None)))
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# /timeline: a student's own OPT dates, worked out by code from the manual's rules
# ---------------------------------------------------------------------------


class TimelineRequest(BaseModel):
    program_end: date = Field(description="Program end date on your Form I-20")
    stem: bool = Field(False, description="Planning a 24-month STEM OPT extension")
    opt_start: date | None = Field(None, description="OPT start date (requested or on your EAD)")
    opt_end: date | None = Field(None, description="OPT end date on your EAD, if you have it")
    dso_recommendation: date | None = Field(None, description="Date your DSO entered the OPT recommendation")
    h1b_start_year: int | None = Field(None, ge=2000, le=2100,
                                       description="Year of the October 1 start date on an H-1B cap petition")
    today: date | None = Field(None, description="For testing: defaults to today")


class TimelineItem(BaseModel):
    key: str
    title: str
    date: str
    end: str | None
    detail: str
    page: int
    quote: str
    section: str
    estimated: bool
    status: Literal["past", "now", "upcoming"]
    days_away: int | None


@app.post("/timeline", response_model=list[TimelineItem], dependencies=[Depends(require_api_key)])
async def timeline(req: TimelineRequest):
    """Your OPT, STEM OPT and cap-gap dates. No model is involved: the dates are computed from the
    manual's rules, and each one comes with the quoted rule and its page. Free and instant."""
    if req.opt_start and req.opt_start < req.program_end - timedelta(days=400):
        raise HTTPException(422, "The OPT start date is long before the program end date: check both dates.")
    if req.opt_start and req.opt_end and req.opt_end < req.opt_start:
        raise HTTPException(422, "The OPT end date is before the OPT start date.")
    return as_dicts(opt_timeline(req.program_end, stem=req.stem, opt_start=req.opt_start, opt_end=req.opt_end,
                                 dso_recommendation=req.dso_recommendation, h1b_start_year=req.h1b_start_year,
                                 today=req.today))


# ---------------------------------------------------------------------------
# /ask/web: the web search fallback
# ---------------------------------------------------------------------------


class WebAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class WebSourceOut(BaseModel):
    number: int
    url: str
    title: str
    page_age: str | None = None


class WebAskResponse(BaseModel):
    answer: str = Field(description="From official websites, with [n] markers for the sources")
    found: bool = Field(description="False when official websites didn't answer it either")
    sources: list[WebSourceOut]
    searches: int
    queries: list[str]
    model: str
    usage: Usage
    latency_ms: int


@app.post("/ask/web", response_model=WebAskResponse, dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def ask_web(req: WebAskRequest, request: Request, s: Settings = Depends(get_settings)):
    """Search official U.S. government websites for a question the documents didn't answer.
    Separate from /ask on purpose: web answers are never mixed into document answers."""
    llm = request.app.state.llms["anthropic"]
    if not s.web_search or not llm.configured:
        raise HTTPException(503, "Web search is not available on this server (it needs Claude).")
    blocked = request.app.state.web_limiter.hit("all")
    if blocked:
        retry_after, _ = blocked
        raise HTTPException(429, "Today's web searches are used up. Try again tomorrow.",
                            headers={"Retry-After": str(retry_after)})
    t0 = time.perf_counter()
    trace = request.app.state.tracer.trace("ask-web", input={"question": req.question})
    gen = trace.child("web-search", "generation", input=req.question, model=s.web_search_model or llm.default_model)
    try:
        r = await web_answer(llm, req.question, s)
    except ProviderError as e:
        gen.fail(e.message)
        trace.fail(f"{e.provider}: {e.message}")
        raise
    gen.end(output=r.answer, model=r.model, metadata={"searches": r.searches, "queries": r.queries,
                                                    "errors": r.errors}, **usage_fields(r.usage))
    trace.end(output={"answer": r.answer, "found": r.found, "sources": [x.url for x in r.sources]},
              metadata={"cost_usd": r.usage.cost_usd, "searches": r.searches})
    return WebAskResponse(answer=r.answer, found=r.found, sources=[WebSourceOut(**vars(x)) for x in r.sources],
                          searches=r.searches, queries=r.queries, model=r.model, usage=r.usage,
                          latency_ms=round((time.perf_counter() - t0) * 1000))


# ---------------------------------------------------------------------------
# /documents
# ---------------------------------------------------------------------------


class DocumentInfo(BaseModel):
    id: int
    source: str
    title: str
    chunks: int
    created_at: str
    private: bool = Field(False, description="Your private upload (only you can see it)")
    expires_at: str | None = Field(None, description="When a private upload is deleted")


@app.get("/documents", response_model=list[DocumentInfo], dependencies=[Depends(require_api_key)])
async def list_documents(request: Request, session: str | None = Depends(visitor_session)):
    """The shared library plus your own private uploads (never anyone else's)."""
    async with request.app.state.pool.connection() as conn:
        rows = await (await conn.execute(
            "SELECT id, source, title, chunk_count, created_at, owner IS NOT NULL, expires_at FROM documents "
            "WHERE (owner IS NULL OR owner = %s) AND (expires_at IS NULL OR expires_at > now()) "
            "ORDER BY owner IS NULL, source", (session,))).fetchall()
    return [DocumentInfo(id=r[0], source=display_source(r[1]), title=r[2], chunks=r[3], created_at=r[4].isoformat(),
                         private=r[5], expires_at=r[6].isoformat() if r[6] else None) for r in rows]


class UploadResult(BaseModel):
    file: str
    status: Literal["added", "updated", "unchanged", "failed"]
    document_id: int | None = None
    chunks: int | None = None
    error: str | None = None


@app.post("/documents", response_model=list[UploadResult],
          dependencies=[Depends(require_api_key), Depends(require_uploads), Depends(rate_limit)])
async def upload_documents(request: Request, files: list[UploadFile] = File(...),
                           s: Settings = Depends(get_settings), session: str | None = Depends(visitor_session)):
    results: list[UploadResult] = []
    pool = request.app.state.pool
    private = s.uploads_private
    max_mb = min(s.max_upload_mb, s.private_upload_max_mb) if private else s.max_upload_mb
    slots = None  # how many more private files this visitor may add
    if private:
        if not session:
            raise HTTPException(400, "Private uploads need a session: upload from the DocuMind app.")
        await delete_expired(pool)
        async with pool.connection() as conn:
            have = (await (await conn.execute("SELECT count(*) FROM documents WHERE owner = %s",
                                              (session,))).fetchone())[0]
        slots = s.private_uploads_per_session - have
    for f in files:
        name = (f.filename or "upload.txt").replace("\\", "/").rsplit("/", 1)[-1][:200]
        if slots is not None and slots <= 0:
            results.append(UploadResult(file=name, status="failed", error=(
                f"you can have {s.private_uploads_per_session} documents at a time: remove one first")))
            continue
        data = await f.read(max_mb * 1024 * 1024 + 1)
        if len(data) > max_mb * 1024 * 1024:
            results.append(UploadResult(file=name, status="failed", error=f"larger than {max_mb} MB"))
            continue
        try:
            if private:
                r = await ingest_bytes(pool, request.app.state.embedder, s, name, data,
                                       source=private_source(session, name), owner=session,
                                       ttl_hours=s.private_upload_ttl_hours, max_chunks=s.private_upload_max_chunks)
                slots -= r.status == "added"
            else:
                r = await ingest_bytes(pool, request.app.state.embedder, s, name, data)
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
async def delete_document(document_id: int, request: Request, s: Settings = Depends(get_settings),
                          session: str | None = Depends(visitor_session)) -> dict:
    async with request.app.state.pool.connection() as conn:
        if s.uploads_private:  # visitors can delete only their own uploads, never the shared library
            cur = await conn.execute("DELETE FROM documents WHERE id = %s AND owner = %s AND owner IS NOT NULL",
                                     (document_id, session))
        else:
            cur = await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    if cur.rowcount == 0:
        raise HTTPException(404, "document not found")
    return {"deleted": document_id}
