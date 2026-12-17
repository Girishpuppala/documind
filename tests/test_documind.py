"""End-to-end tests against a real Postgres + pgvector database.

Model calls (embeddings, chat, Cohere) are mocked, so no API keys or Ollama are needed.
Set TEST_DATABASE_URL to point at an empty database with pgvector available, e.g.
    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/documind_test pytest
"""

import hashlib
import json
import os
import re
import sys
import types
from pathlib import Path

import psycopg
import pytest
import respx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample"
TEST_DB = os.getenv("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/documind_test")
DIM = 256
OLLAMA = "http://ollama-test:11434"

try:
    psycopg.connect(TEST_DB, connect_timeout=3).close()
except psycopg.OperationalError:
    pytest.skip(f"no test database at {TEST_DB}", allow_module_level=True)

from app.config import get_settings  # noqa: E402
from app.rag.answer import IDK_ANSWER, extract_citations, is_idk  # noqa: E402
from app.rag.ingest import chunk_text, clean_text, load_bytes  # noqa: E402
from app.rag.retrieve import or_query, reciprocal_rank_fusion  # noqa: E402

# ---- fakes ----------------------------------------------------------------------


def fake_vector(text: str) -> list[float]:
    """Bag-of-words hashed into DIM buckets: texts sharing words get similar vectors."""
    vec = [0.0] * DIM
    text = re.sub(r"^search_(query|document): ", "", text)
    stop = {"the", "and", "for", "are", "can", "with", "what", "how", "does", "plan", "plans", "per"}
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) > 2 and w not in stop:
            vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    vec[0] += 0.01  # never all-zero
    return vec


def mock_embeddings(router: respx.Router):
    def handler(request):
        inputs = json.loads(request.content)["input"]
        return respx.MockResponse(200, json={"embeddings": [fake_vector(t) for t in inputs]})
    return router.post(f"{OLLAMA}/api/embed").mock(side_effect=handler)


def mock_chat(router: respx.Router, content: str):
    return router.post(f"{OLLAMA}/api/chat").respond(json={
        "model": "llama-test", "message": {"role": "assistant", "content": content},
        "done": True, "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 12})


# ---- fixtures -------------------------------------------------------------------


def reset_db():
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, meta CASCADE")


@pytest.fixture
def env(monkeypatch):
    values = {"DATABASE_URL": TEST_DB, "EMBED_DIM": str(DIM), "EMBED_MODEL": "fake-embed",
              "EMBED_PROVIDER": "ollama", "OLLAMA_BASE_URL": OLLAMA, "OLLAMA_DEFAULT_MODEL": "llama-test",
              "RERANK_PROVIDER": "none", "DEFAULT_PROVIDER": "ollama", "DOCUMIND_API_KEY": "",
              "ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": "", "CHUNK_TOKENS": "200",
              "UPLOADS_ENABLED": "true", "RATE_LIMIT_PER_MINUTE": "0", "RATE_LIMIT_PER_DAY": "0",
              "RATE_LIMIT_GLOBAL_PER_DAY": "0", "QUERY_REWRITE": "false"}
    for k, v in values.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    reset_db()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.fixture
def router():
    with respx.mock(assert_all_called=False) as r:
        mock_embeddings(r)
        yield r


@pytest.fixture
def client(env, router):
    from app.main import app
    with TestClient(app) as c:
        yield c


def upload_samples(client: TestClient) -> list[dict]:
    files = [("files", (p.name, p.read_bytes())) for p in sorted(SAMPLE.glob("*.md"))]
    r = client.post("/documents", files=files)
    assert r.status_code == 200, r.text
    return r.json()


# ---- unit tests -------------------------------------------------------------------


def test_chunking_overlaps_and_respects_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(12))
    chunks = chunk_text(text, chunk_tokens=200, overlap=0.15)
    assert len(chunks) > 3
    max_words = int(200 * 0.75)
    assert all(len(c.text.split()) <= max_words for c in chunks)
    for a, b in zip(chunks, chunks[1:]):  # each chunk starts with the end of the previous one
        assert b.text.split("\n\n")[0] in a.text


def test_long_paragraph_is_split():
    chunks = chunk_text("word " * 1000, chunk_tokens=100, overlap=0.1)
    assert len(chunks) >= 10


def test_clean_and_load():
    assert clean_text("data-\nbase   is\n\n\n\nfast") == "database is\n\nfast"
    assert clean_text("file Form I-\n765 as an F-\n1 student") == "file Form I-765 as an F-1 student"
    assert clean_text("practical training.[59] The student[60], and (OPT)[61]") == \
        "practical training. The student, and (OPT)"
    assert clean_text("[3] stays when it starts a line") == "[3] stays when it starts a line"
    html = b"<html><title>Guide</title><nav>Menu</nav><main><p>Hello <b>there</b></p></main><script>x()</script></html>"
    doc = load_bytes("guide.html", html)
    assert doc.title == "Guide" and "Hello" in doc.pages[0] and "Menu" not in doc.pages[0]
    assert load_bytes("notes.md", b"# My Notes\n\ntext").title == "My Notes"
    with pytest.raises(ValueError):
        load_bytes("image.png", b"...")


def test_or_query_is_safe():
    assert or_query("What's the refund window?") == "what | the | refund | window"  # Postgres drops stopwords
    assert or_query("a & | ! ( ) :*") is None
    assert "'" not in (or_query("O'Brien's 'quote'") or "")


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion({"vector": [1, 2, 3], "keyword": [3, 4, 1]}, k=60)
    assert max(fused, key=fused.get) in (1, 3)
    assert fused[1] > fused[2] and fused[3] > fused[4]


def test_citation_parsing_and_idk():
    assert extract_citations("A [1]. B [2][3]. C [1, 4]. D [9].", 4) == ([1, 2, 3, 4], [9])
    assert is_idk(IDK_ANSWER)
    assert is_idk("The provided documents do not contain that information.")
    assert not is_idk("Refunds take 5 to 10 business days [1].")
    # Declining, then adding related rules with citations, is still a decline
    assert is_idk(IDK_ANSWER + "\n\nThe sources don't give processing times. Related:\n- Motions take 30 days [1].", 1)
    # A partial answer that says what's missing and then answers is not
    assert not is_idk("The sources don't mention offer letters, but OPT employers must report [1].", 1)


# ---- API tests ------------------------------------------------------------------


def test_ingest_list_reupload_delete(client):
    results = upload_samples(client)
    assert {r["status"] for r in results} == {"added"}
    assert client.get("/health").json()["chunks"] > 6
    docs = client.get("/documents").json()
    assert len(docs) == 6
    again = upload_samples(client)
    assert {r["status"] for r in again} == {"unchanged"}  # same content: skipped
    doc_id = docs[0]["id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert len(client.get("/documents").json()) == 5


def test_upload_rejects_unsupported(client):
    r = client.post("/documents", files=[("files", ("photo.png", b"\x89PNG"))])
    assert r.status_code == 400


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_search_finds_the_right_document(client, mode):
    upload_samples(client)
    r = client.post("/search", json={"query": "refund annual plan within 30 days", "mode": mode, "top_k": 3})
    assert r.status_code == 200
    hits = r.json()
    assert hits[0]["source"] == "billing-and-refunds.md"
    assert "fused" in hits[0]["scores"]


def test_ask_returns_cited_answer(client, router):
    upload_samples(client)
    mock_chat(router, "Annual plans can be refunded in full within 30 days of the first paid charge [1].")
    r = client.post("/ask", json={"question": "Can I get a refund on an annual plan?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["idk"] is False
    assert len(body["sources"]) == 5
    assert body["citations"][0]["number"] == 1
    assert body["citations"][0]["chunk_id"] == body["sources"][0]["chunk_id"]  # [1] maps to source 1
    refunds = [x for x in body["sources"] if (x["section"] or "").endswith("Refunds")]
    assert refunds and refunds[0]["source"] == "billing-and-refunds.md"
    assert body["usage"] == {"input_tokens": 100, "output_tokens": 12, "cost_usd": 0.0}  # Ollama is free
    assert body["latency"]["total_ms"] >= body["latency"]["retrieval_ms"]
    # The prompt sent to the model contains numbered sources and the question
    sent = json.loads(router.routes[-1].calls[0].request.content)
    assert sent["messages"][0]["role"] == "system" and "[1]" in sent["messages"][1]["content"]


def test_ask_detects_idk_and_invalid_citations(client, router):
    upload_samples(client)
    mock_chat(router, IDK_ANSWER)
    assert client.post("/ask", json={"question": "Who is the CEO?"}).json()["idk"] is True
    mock_chat(router, "Something [7].")
    body = client.post("/ask", json={"question": "Who is the CEO?", "top_k": 3}).json()
    assert body["invalid_citations"] == [7] and body["citations"] == []


def test_ask_with_empty_index_skips_the_llm(client, router):
    chat = mock_chat(router, "should not be called")
    body = client.post("/ask", json={"question": "anything?"}).json()
    assert body["answer"] == IDK_ANSWER and body["idk"] is True and body["sources"] == []
    assert not chat.called


def test_ask_streaming(client, router):
    upload_samples(client)
    stream_body = "\n".join(json.dumps(x) for x in [
        {"message": {"content": "Backups run every 6 hours "}, "done": False},
        {"message": {"content": "[1]."}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 8},
    ]) + "\n"
    router.post(f"{OLLAMA}/api/chat").respond(text=stream_body)
    r = client.post("/ask", json={"question": "How often are backups taken?", "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    assert events[0]["type"] == "sources" and events[0]["sources"]
    assert "".join(e["delta"] for e in events if e["type"] == "delta") == "Backups run every 6 hours [1]."
    done = events[-1]
    assert done["type"] == "done" and done["citations"][0]["number"] == 1
    assert done["usage"] == {"input_tokens": 50, "output_tokens": 8, "cost_usd": 0.0}
    assert r.text.rstrip().endswith("data: [DONE]")


def test_ask_unconfigured_provider(client):
    r = client.post("/ask", json={"question": "hi", "provider": "anthropic"})
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["error"]["message"]


def test_chat_endpoint(client, router):
    mock_chat(router, "Hello!")
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
    assert r.json()["content"] == "Hello!" and r.json()["provider"] == "ollama"


def test_api_key_required_when_set(env, router):
    env.setenv("DOCUMIND_API_KEY", "secret")
    get_settings.cache_clear()
    from app.main import app
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/documents").status_code == 401
        assert c.get("/documents", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_embedding_model_change_is_refused(env, router):
    from app.main import app
    with TestClient(app):
        pass  # creates tables recording the fake-embed model and its size
    env.setenv("EMBED_MODEL", "other-model")
    get_settings.cache_clear()
    from app.db import EmbeddingMismatch
    with pytest.raises(EmbeddingMismatch):
        with TestClient(app):
            pass


def test_cohere_reranker_reorders(env, router):
    env.setenv("RERANK_PROVIDER", "cohere")
    env.setenv("COHERE_API_KEY", "co-test")
    get_settings.cache_clear()
    sent: list[list[str]] = []

    def rerank(request):
        docs = json.loads(request.content)["documents"]
        sent.append(docs)
        # Reverse the order: the candidate sent last should come back first
        return respx.MockResponse(200, json={"results": [
            {"index": i, "relevance_score": round(0.01 * (i + 1), 3)} for i in range(len(docs))]})

    route = router.post("https://api.cohere.com/v2/rerank").mock(side_effect=rerank)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        hits = c.post("/search", json={"query": "pricing plans", "top_k": 3, "rerank": True}).json()
        assert hits[0]["text"] == sent[0][-1] and hits[0]["scores"]["rerank"] == round(0.01 * len(sent[0]), 3)
        assert [h["scores"]["rerank"] for h in hits] == sorted([h["scores"]["rerank"] for h in hits], reverse=True)
        assert c.post("/search", json={"query": "pricing plans", "rerank": False}).status_code == 200
        assert route.call_count == 1  # rerank=false skips the reranker


def test_flashrank_reranker(env, router, monkeypatch):
    class FakeRanker:
        def __init__(self, **kw):
            pass

        def rerank(self, req):
            return [{"id": p["id"], "text": p["text"], "score": 1.0 if "AES-256" in p["text"] else 0.0}
                    for p in req.passages]

    class FakeRequest:
        def __init__(self, query, passages):
            self.query, self.passages = query, passages

    monkeypatch.setitem(sys.modules, "flashrank", types.SimpleNamespace(Ranker=FakeRanker, RerankRequest=FakeRequest))
    env.setenv("RERANK_PROVIDER", "flashrank")
    get_settings.cache_clear()
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        hits = c.post("/search", json={"query": "workspace plans", "top_k": 2, "rerank": True}).json()
        assert "AES-256" in hits[0]["text"]


def test_run_evals_end_to_end(client, router, tmp_path):
    """Run the real eval script against the API with a fake model and judge."""
    sys.path.insert(0, str(ROOT / "evals"))
    import run_evals

    upload_samples(client)

    def chat(request):
        msgs = json.loads(request.content)["messages"]
        text = msgs[-1]["content"]
        if text.startswith("You are grading"):
            reply = '{"correct": true, "reason": "matches"}'
        elif "Question: Who is the CEO" in text:
            reply = IDK_ANSWER
        else:
            reply = "Here is the answer [1]."
        return respx.MockResponse(200, json={"model": "m", "message": {"content": reply}, "done": True,
                                             "prompt_eval_count": 10, "eval_count": 5})

    router.post(f"{OLLAMA}/api/chat").mock(side_effect=chat)
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text("\n".join(json.dumps(x) for x in [
        {"id": "a", "question": "Can I get a refund on an annual plan?", "expected_answer": "30 days",
         "expected_sources": ["billing-and-refunds.md"], "answerable": True},
        {"id": "b", "question": "Who is the CEO of Northwind Cloud?", "expected_answer": IDK_ANSWER,
         "expected_sources": [], "answerable": False},
    ]))
    out = tmp_path / "results.md"
    args = ["--api", "http://testserver", "--set", str(eval_set), "--out", str(out), "--compare"]
    real_client = run_evals.httpx.Client
    run_evals.httpx.Client = lambda **kw: client  # route the script's HTTP calls into the test app
    try:
        assert run_evals.main(args) == 0
    finally:
        run_evals.httpx.Client = real_client
    report = out.read_text()
    assert "| Retrieval hit rate@5 | 100% (1/1) | 100% (1/1) |" in report
    assert "| \"I don't know\" accuracy (all) | 100% (2/2) | 100% (2/2) |" in report
    assert len(out.with_suffix(".jsonl").read_text().splitlines()) == 4


def test_eval_set_is_well_formed():
    items = [json.loads(l) for l in (ROOT / "evals" / "eval_set.jsonl").read_text().splitlines()]
    assert len(items) == 40
    assert sum(not it["answerable"] for it in items) == 5
    names = {p.name for p in SAMPLE.iterdir()}
    for it in items:
        assert set(it["expected_sources"]) <= names, it["id"]


def test_uscis_eval_set_is_well_formed():
    items = [json.loads(l) for l in (ROOT / "evals" / "uscis_eval_set.jsonl").read_text().splitlines()]
    assert len(items) == 40 and len({it["id"] for it in items}) == 40
    assert sum(not it["answerable"] for it in items) == 6
    for it in items:
        assert it["question"] and it["expected_answer"], it["id"]
        if it["answerable"]:
            assert it["expected_pages"] and all(1 <= p <= 2840 for p in it["expected_pages"]), it["id"]


def test_retrieval_hit_matches_pages_within_one():
    sys.path.insert(0, str(ROOT / "evals"))
    import run_evals
    item = {"expected_sources": [], "expected_pages": [479]}
    src = lambda page: {"source": "policy-manual/Policy Manual _ USCIS.pdf", "page": page}
    assert run_evals.retrieval_hit(item, [src(10), src(480)])
    assert run_evals.retrieval_hit(item, [src(478)])
    assert not run_evals.retrieval_hit(item, [src(477), src(481), src(None)])
    assert run_evals.retrieval_hit({"expected_sources": ["Policy Manual _ USCIS.pdf"], "expected_pages": []}, [src(5)])
    assert not run_evals.retrieval_hit({"expected_sources": ["other.pdf"], "expected_pages": [479]}, [src(479)])


# ---- tools, cost, rate limits, uploads switch ----------------------------------

from app.costs import cost_usd  # noqa: E402
from app.llm import Usage  # noqa: E402
from app.ratelimit import RateLimiter  # noqa: E402
from app.tools import calculate, current_date, run_tool  # noqa: E402


def test_calculator_is_safe_and_correct():
    assert calculate("(1250 * 12) / 52") == 288.4615384615
    assert calculate("2 ** 10 + sqrt(16) - abs(-3)") == 1025
    assert calculate("7 // 2 + 7 % 2") == 4
    assert calculate("2^3") == 8
    for bad in ["__import__('os').system('ls')", "open('x')", "a + 1", "2 ** 100000", "[1, 2]"]:
        assert run_tool("calculator", {"expression": bad}).startswith("error"), bad
    assert run_tool("calculator", {"expression": "1/0"}).startswith("error")


def test_current_date_tool():
    d = current_date("America/Indianapolis")
    assert len(d["date"]) == 10 and d["timezone"] == "America/Indianapolis" and d["weekday"]
    assert json.loads(run_tool("get_current_date", {}))["timezone"] == "UTC"
    assert run_tool("get_current_date", {"timezone": "Mars/Base"}).startswith("error")
    assert run_tool("nope", {}).startswith("error")


def test_cost_calculation(env):
    s = get_settings()
    assert cost_usd("anthropic", "claude-sonnet-5-5", Usage(input_tokens=1_000_000, output_tokens=100_000), s) == 3.0
    assert cost_usd("anthropic", "claude-sonnet-5-5-20261001", Usage(input_tokens=500_000, output_tokens=0), s) == 1.0
    assert cost_usd("openai", "unknown-model", Usage(input_tokens=10, output_tokens=10), s) is None
    assert cost_usd("ollama", "llama3.2", Usage(input_tokens=10, output_tokens=10), s) == 0.0


def test_rate_limiter_windows():
    rl = RateLimiter(per_minute=2, per_day=3, global_per_day=0)
    assert rl.hit("a") is None and rl.hit("a") is None
    retry, reason = rl.hit("a")
    assert "minute" in reason and 1 <= retry <= 61
    assert rl.hit("b") is None  # other visitors are separate
    g = RateLimiter(global_per_day=2)
    assert g.hit("x") is None and g.hit("y") is None
    assert "daily" in g.hit("z")[1]
    assert RateLimiter().hit("anyone") is None  # all zero = off


def test_rate_limit_and_uploads_switch_on_the_api(env, router):
    env.setenv("RATE_LIMIT_PER_MINUTE", "2")
    env.setenv("UPLOADS_ENABLED", "false")
    get_settings.cache_clear()
    mock_chat(router, "Hi")
    from app.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["uploads_enabled"] is False
        r = c.post("/documents", files=[("files", ("a.md", b"# A\n\ntext"))])
        assert r.status_code == 403
        body = {"messages": [{"role": "user", "content": "hi"}]}
        assert c.post("/chat", json=body).status_code == 200
        assert c.post("/chat", json=body).status_code == 200
        r = c.post("/chat", json=body)
        assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
        # A different visitor (as the UI reports via X-Forwarded-For) isn't affected
        assert c.post("/chat", json=body, headers={"X-Forwarded-For": "203.0.113.9"}).status_code in (200, 429)


def test_chat_tools_with_claude(env, router):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    replies = iter([
        {"model": "claude-sonnet-5-5", "stop_reason": "tool_use", "usage": {"input_tokens": 300, "output_tokens": 40},
         "content": [{"type": "text", "text": "Let me calculate."},
                     {"type": "tool_use", "id": "tu_1", "name": "calculator", "input": {"expression": "17 * 23"}}]},
        {"model": "claude-sonnet-5-5", "stop_reason": "end_turn", "usage": {"input_tokens": 360, "output_tokens": 10},
         "content": [{"type": "text", "text": "17 × 23 = 391."}]},
    ])
    route = router.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=lambda req: respx.MockResponse(200, json=next(replies)))
    from app.main import app
    with TestClient(app) as c:
        r = c.post("/chat", json={"provider": "anthropic", "use_tools": True,
                                  "messages": [{"role": "user", "content": "What is 17 times 23?"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["content"] == "17 × 23 = 391."
    assert body["tool_calls"] == [{"name": "calculator", "arguments": {"expression": "17 * 23"}, "result": "391"}]
    assert body["usage"]["input_tokens"] == 660 and body["usage"]["output_tokens"] == 50
    assert body["usage"]["cost_usd"] == round(660 * 2 / 1e6 + 50 * 10 / 1e6, 6)
    first, second = (json.loads(call.request.content) for call in route.calls)
    assert {t["name"] for t in first["tools"]} == {"calculator", "get_current_date"}
    assert second["messages"][-1]["content"][0] == {"type": "tool_result", "tool_use_id": "tu_1", "content": "391"}


def test_claude_models_that_reject_temperature_are_retried_without_it(env, router):
    """Newer Claude models answer 400 to `temperature`: retry without it, then stop sending it."""
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    from app.llm import AnthropicLLM
    AnthropicLLM._no_temperature.clear()
    AnthropicLLM._temperature_ok.clear()

    def anthropic(request):
        body = json.loads(request.content)
        if "temperature" in body:
            return respx.MockResponse(400, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": "`temperature` is deprecated for this model."}})
        return respx.MockResponse(200, json={"model": body["model"], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": 5, "output_tokens": 3},
                                             "content": [{"type": "text", "text": "ok"}]})

    route = router.post("https://api.anthropic.com/v1/messages").mock(side_effect=anthropic)
    from app.main import app
    body = {"provider": "anthropic", "model": "claude-haiku-5-5", "temperature": 0,
            "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as c:
        r = c.post("/chat", json=body)
        assert r.status_code == 200 and r.json()["content"] == "ok", r.text
        assert len(route.calls) == 2  # rejected once, then retried without temperature
        assert c.post("/chat", json=body).status_code == 200
        assert len(route.calls) == 3  # remembered: no second rejection
        assert c.post("/chat", json={**body, "use_tools": True}).status_code == 200
    assert all("temperature" not in json.loads(call.request.content) for call in route.calls[1:])
    AnthropicLLM._no_temperature.clear()


def test_chat_tools_with_openai(env, router):
    env.setenv("OPENAI_API_KEY", "sk-test")
    get_settings.cache_clear()
    replies = iter([
        {"model": "gpt-5.6-sol", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
         "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
             {"id": "call_1", "type": "function",
              "function": {"name": "get_current_date", "arguments": '{"timezone": "America/Indianapolis"}'}}]}}]},
        {"model": "gpt-5.6-sol", "usage": {"prompt_tokens": 150, "completion_tokens": 15},
         "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Today is Monday."}}]},
    ])
    route = router.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=lambda req: respx.MockResponse(200, json=next(replies)))
    from app.main import app
    with TestClient(app) as c:
        body = c.post("/chat", json={"provider": "openai", "use_tools": True,
                                     "messages": [{"role": "user", "content": "What day is it?"}]}).json()
    assert body["content"] == "Today is Monday."
    assert body["tool_calls"][0]["name"] == "get_current_date"
    assert json.loads(body["tool_calls"][0]["result"])["timezone"] == "America/Indianapolis"
    sent = json.loads(route.calls[1].request.content)
    assert sent["messages"][-1]["role"] == "tool" and sent["messages"][-1]["tool_call_id"] == "call_1"
    assert sent["tools"][0]["type"] == "function"


def test_chat_tools_with_ollama_and_tool_errors(env, router):
    replies = iter([
        {"model": "llama-test", "done": True, "prompt_eval_count": 50, "eval_count": 9,
         "message": {"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "1/0"}}}]}},
        {"model": "llama-test", "done": True, "done_reason": "stop", "prompt_eval_count": 60, "eval_count": 7,
         "message": {"role": "assistant", "content": "You can't divide by zero."}},
    ])
    route = router.post(f"{OLLAMA}/api/chat").mock(side_effect=lambda req: respx.MockResponse(200, json=next(replies)))
    from app.main import app
    with TestClient(app) as c:
        body = c.post("/chat", json={"use_tools": True, "messages": [{"role": "user", "content": "1/0?"}]}).json()
    assert body["content"] == "You can't divide by zero."
    assert body["tool_calls"][0]["result"].startswith("error")  # the error went back to the model
    assert json.loads(route.calls[1].request.content)["messages"][-1]["role"] == "tool"
    assert body["usage"]["cost_usd"] == 0.0


def test_chat_tools_reject_streaming(client):
    r = client.post("/chat", json={"use_tools": True, "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400


# ---- sharper answers: cleanup, sections, neighbors ----------------------------

from app.rag import ingest as ingest_mod  # noqa: E402
from app.rag.ingest import (SectionTracker, chunk_document, document_units, embedding_text,  # noqa: E402
                            remove_repeated_lines, LoadedDoc)

MANUAL_LIKE = [
    "Volume 2 - Nonimmigrants\nPart F - Students (F, M)\nChapter 5 - Practical Training\nA. General\n"
    "Practical training is employment directly related to a student's major area of study.\n[1]\n"
    "12/11/26, 12:43 PM Policy Manual | USCIS\nhttps://www.uscis.gov/book/export/html/68600 1/4",
    "B. F-1 Student Curricular Practical Training\nCPT must be an integral part of an established curriculum.\n"
    "To participate in CPT, students must:\n1. Have completed one full academic year\n"
    "12/11/26, 12:43 PM Policy Manual | USCIS\nhttps://www.uscis.gov/book/export/html/68600 2/4",
    "C. F-1 Student Optional Practical Training\n2. Post-Completion OPT\n"
    "A student may apply no earlier than 90 days before the program end date.\n"
    "12/11/26, 12:43 PM Policy Manual | USCIS\nhttps://www.uscis.gov/book/export/html/68600 3/4",
    "Footnotes\n[^ 7] See 8 CFR 214.2(f)(10).\nPart G - Exchange Visitors\nExchange visitor rules start here.\n"
    "12/11/26, 12:43 PM Policy Manual | USCIS\nhttps://www.uscis.gov/book/export/html/68600 4/4",
]


def test_repeated_page_headers_and_footers_are_removed():
    cleaned = remove_repeated_lines(MANUAL_LIKE)
    joined = "\n".join(cleaned)
    assert "PM Policy Manual" not in joined and "book/export" not in joined
    assert "Practical training is employment" in joined


def test_sections_follow_the_headings():
    units = document_units(MANUAL_LIKE, max_words=300, paged=True)
    where = {u.text[:25]: (u.section, u.page) for u in units}
    general = where["Practical training is emp"]
    assert general == ("Volume 2 - Nonimmigrants › Part F - Students (F, M) › Chapter 5 - Practical Training › "
                       "A. General", 1)
    assert where["A student may apply no ea"][0].endswith("C. F-1 Student Optional Practical Training › "
                                                          "2. Post-Completion OPT")
    # "1. Have completed one full academic year" is a list item, not a heading
    cpt = next(u for u in units if "To participate in CPT" in u.text)
    assert "1. Have completed one full academic year" in cpt.text
    assert cpt.section.endswith("B. F-1 Student Curricular Practical Training")
    assert where["Footnote 7: See 8 CFR 214"][0].endswith("Chapter 5 - Practical Training › Footnotes")
    assert where["Exchange visitor rules st"][0] == "Volume 2 - Nonimmigrants › Part G - Exchange Visitors"
    assert not any(u.text == "[1]" for u in units)  # lone footnote markers dropped


def test_breadcrumbs_and_markdown_headings():
    t = SectionTracker()
    assert t.breadcrumb("Home > Policy Manual > Volume 2 - Nonimmigrants > Part F - Students (F, M) >")
    assert t.current == "Volume 2 - Nonimmigrants › Part F - Students (F, M)"
    md = document_units(["# Guide\n\nIntro text here.\n\n## Refunds\n\nRefunds take 5 days."], 300, paged=False)
    assert [u.section for u in md if u.text.startswith("Refunds take")] == ["Guide › Refunds"]


def test_chunks_stay_inside_one_section_and_embed_their_heading(env):
    long_a = "\n\n".join(f"Rule A{i}. " + "alpha " * 60 for i in range(6))
    long_b = "\n\n".join(f"Rule B{i}. " + "beta " * 60 for i in range(6))
    doc = LoadedDoc("Guide", [f"# Guide\n\n## Section A\n\n{long_a}\n\n## Section B\n\n{long_b}"])
    chunks = chunk_document(doc, get_settings())
    for c in chunks:
        assert not ("alpha" in c.text and "beta" in c.text)  # never mixes the two sections
    assert {c.section for c in chunks} == {"Guide › Section A", "Guide › Section B"}
    assert embedding_text("Guide", chunks[0]).startswith("Guide\nGuide › Section A\n\n")


def test_neighbors_add_surrounding_text_without_repeats(client):
    body = "\n\n".join(f"Paragraph {i}: " + " ".join(f"w{i}x{j}" for j in range(70)) for i in range(8))
    doc = f"# Handbook\n\n## Leave\n\n{body}\n\n## Other\n\nUnrelated text about parking permits and lots."
    assert client.post("/documents", files=[("files", ("handbook.md", doc.encode()))]).status_code == 200
    hits = client.post("/search", json={"query": "w4x10 w4x11 paragraph 4", "top_k": 1, "mode": "keyword"}).json()
    h = hits[0]
    assert "w4x10" in h["text"] and h["section"] == "Handbook › Leave"
    assert h["context_before"] and h["context_after"]
    assert h["context_before"][-40:] not in h["text"][:200]  # overlap isn't shown twice
    assert "parking" not in h["context_after"]  # never pulls in another section


def test_prompt_includes_section_and_context(client, router):
    upload_samples(client)
    mock_chat(router, "Backups run every 6 hours [1].")
    client.post("/ask", json={"question": "How often are backups taken?"})
    prompt = json.loads(router.routes[-1].calls[0].request.content)["messages"][1]["content"]
    assert "Section: Security and Data Protection › Backups" in prompt


def test_new_ingest_version_reprocesses_files(client, monkeypatch):
    assert {r["status"] for r in upload_samples(client)} == {"added"}
    assert {r["status"] for r in upload_samples(client)} == {"unchanged"}
    monkeypatch.setattr(ingest_mod, "INGEST_VERSION", ingest_mod.INGEST_VERSION + 1)
    assert {r["status"] for r in upload_samples(client)} == {"updated"}


def test_old_database_is_upgraded_in_place(env, router):
    """A database made by the first version of DocuMind keeps its data and gains the new column."""
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute(f"""
            CREATE TABLE documents (id SERIAL PRIMARY KEY, source TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
                content_hash TEXT NOT NULL, chunk_count INTEGER NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now());
            CREATE TABLE chunks (id BIGSERIAL PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id)
                ON DELETE CASCADE, chunk_index INTEGER NOT NULL, page INTEGER, text TEXT NOT NULL,
                tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
                embedding VECTOR({DIM}) NOT NULL);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO meta VALUES ('embed_model', 'fake-embed'), ('embed_dim', '{DIM}');
            INSERT INTO documents (source, title, content_hash, chunk_count) VALUES ('old.md', 'Old', 'h', 1);
            INSERT INTO chunks (document_id, chunk_index, text, embedding)
                VALUES (1, 0, 'Legacy refunds take thirty days', '[{",".join(["0.1"] * DIM)}]');
        """)
    from app.main import app
    with TestClient(app) as c:
        hits = c.post("/search", json={"query": "legacy refunds", "mode": "keyword"}).json()
        assert hits[0]["text"] == "Legacy refunds take thirty days" and hits[0]["section"] is None
    with psycopg.connect(TEST_DB) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "3"
        assert conn.execute("SELECT owner, expires_at FROM documents").fetchone() == (None, None)


def test_version_2_database_gains_private_uploads_and_keeps_data(env, router):
    """Like the live Neon database: version 2, with data. Only the version 3 step runs."""
    from app.db import schema_sql
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute(schema_sql(DIM).replace("""    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    owner TEXT,                       -- NULL: the shared library. Otherwise a visitor's private upload
    expires_at TIMESTAMPTZ            -- private uploads are deleted after this""",
                                              "    created_at TIMESTAMPTZ NOT NULL DEFAULT now()"))
        conn.execute(f"""
            INSERT INTO meta VALUES ('embed_model', 'fake-embed'), ('embed_dim', '{DIM}'), ('schema_version', '2');
            INSERT INTO documents (source, title, content_hash, chunk_count) VALUES ('manual.pdf', 'Manual', 'h', 1);
            INSERT INTO chunks (document_id, chunk_index, page, section, text, embedding)
                VALUES (1, 0, 3, 'Volume 1', 'Refunds take thirty days', '[{",".join(["0.1"] * DIM)}]');""")
        ctid_before = conn.execute("SELECT ctid FROM chunks").fetchone()[0]
    from app.main import app
    with TestClient(app) as c:
        hits = c.post("/search", json={"query": "refunds", "mode": "keyword"}).json()
        assert hits[0]["section"] == "Volume 1" and hits[0]["page"] == 3
    with psycopg.connect(TEST_DB) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "3"
        # the version 2 step (which rebuilds the keyword column) didn't run again: rows weren't rewritten
        assert conn.execute("SELECT ctid FROM chunks").fetchone()[0] == ctid_before


# ---- query understanding ---------------------------------------------------------

from app.rag.query import normalize_query  # noqa: E402
from app.rag.retrieve import query_tokens  # noqa: E402


def test_shorthand_becomes_official_terms():
    assert normalize_query("when can i file for a h1b visa?") == "when can i file for a H-1B visa?"
    assert normalize_query("f1 student, i765 and i 20") == "F-1 student, I-765 and I-20"
    assert normalize_query("l1a or o1?") == "L-1A or O-1?"
    assert normalize_query("what is an ead") == "what is an ead (employment authorization document)"
    assert query_tokens("H-1B cap-subject petition") == ["h-1b", "cap-subject", "petition"]
    assert query_tokens("'; DROP TABLE chunks; --") == ["drop", "table", "chunks"]


def test_keyword_search_weights_rare_words(client):
    common = "\n\n".join(f"## Visa topic {i}\n\nGeneral visa filing information number {i}." for i in range(8))
    rare = "## Cap petitions\n\nAn employer can file an H-1B cap-subject petition starting April 1."
    client.post("/documents", files=[("files", ("visas.md", f"# Visas\n\n{common}\n\n{rare}".encode()))])
    hits = client.post("/search", json={"query": "when can i file for a h1b visa", "mode": "keyword", "top_k": 3}).json()
    assert "H-1B cap-subject" in hits[0]["text"]  # rare "H-1B" beats common "visa" and "file"


def test_query_rewrite_feeds_search_and_cost(env, router):
    env.setenv("QUERY_REWRITE", "true")
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    calls = []

    def anthropic(request):
        body = json.loads(request.content)
        calls.append(body)
        if body["model"] == "claude-haiku-5-5":  # the rewrite call uses the small model
            return respx.MockResponse(200, json={"model": "claude-haiku-5-5", "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "output_tokens": 30},
                "content": [{"type": "text", "text": '{"queries": ["data backup frequency retention"]}'}]})
        return respx.MockResponse(200, json={"model": "claude-sonnet-5-5", "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 50},
            "content": [{"type": "text", "text": "The documents don't mention snapshots. Backups run every 6 hours [1]."}]})

    router.post("https://api.anthropic.com/v1/messages").mock(side_effect=anthropic)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "how often r snapshots", "provider": "anthropic"}).json()
    assert body["retrieval"]["search_queries"] == ["data backup frequency retention"]
    assert [x["model"] for x in calls] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert body["usage"]["input_tokens"] == 1200 and body["usage"]["output_tokens"] == 80
    expected = round(200 * 0.10 / 1e6 + 30 * 0.50 / 1e6 + 1000 * 2 / 1e6 + 50 * 10 / 1e6, 6)
    assert abs(body["usage"]["cost_usd"] - expected) < 1e-6
    # A partial answer with a citation is an answer, not "I don't know"
    assert body["idk"] is False and body["citations"]


def test_query_rewrite_failure_falls_back(env, router):
    env.setenv("QUERY_REWRITE", "true")
    get_settings.cache_clear()
    replies = iter(["not json at all", "Backups run every 6 hours [1]."])
    router.post(f"{OLLAMA}/api/chat").mock(side_effect=lambda req: respx.MockResponse(200, json={
        "model": "llama-test", "message": {"content": next(replies)}, "done": True,
        "prompt_eval_count": 10, "eval_count": 5}))
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "How often are backups taken?"}).json()
    assert body["retrieval"]["search_queries"] == [] and body["answer"].startswith("Backups")


def test_ask_on_empty_index_skips_rewrite_too(env, router):
    env.setenv("QUERY_REWRITE", "true")
    get_settings.cache_clear()
    chat = mock_chat(router, "should not be called")
    from app.main import app
    with TestClient(app) as c:
        assert c.post("/ask", json={"question": "anything?"}).json()["idk"] is True
    assert not chat.called


# ---- asking about specific documents --------------------------------------------

from app.rag.query import is_broad  # noqa: E402

RESUME = (b"# Jane Doe Resume\n\n## Experience\n\nData engineer at Acme since 2022, building Python pipelines.\n\n"
          b"## Education\n\nMS in Computer Science, 2021.\n\n## Skills\n\nPython, SQL, FastAPI, Docker.")


def upload(client, name: str, data: bytes) -> int:
    r = client.post("/documents", files=[("files", (name, data))])
    assert r.status_code == 200, r.text
    return r.json()[0]["document_id"]


def test_broad_question_detection():
    for q in ["what does teh uploaded document says", "summarize my resume", "key points?", "what is this file about"]:
        assert is_broad(q), q
    for q in ["When can I apply for OPT?", "what does OPT stand for", "what is the cap-gap extension"]:
        assert not is_broad(q), q


def test_search_can_be_limited_to_one_document(client):
    upload_samples(client)
    resume_id = upload(client, "resume.md", RESUME)
    for mode in ["vector", "keyword", "hybrid"]:
        hits = client.post("/search", json={"query": "Python pipelines and backups", "mode": mode,
                                            "document_ids": [resume_id]}).json()
        assert hits and {h["document_id"] for h in hits} == {resume_id}, mode


def test_small_document_is_read_whole(client, router):
    upload_samples(client)
    resume_id = upload(client, "resume.md", RESUME)
    chat = mock_chat(router, "Jane is a data engineer at Acme [1] with an MS in Computer Science [2].")
    body = client.post("/ask", json={"question": "what does teh uploaded document says",
                                     "document_ids": [resume_id]}).json()
    assert body["retrieval"]["scope"] == "whole_document"
    assert {s["source"] for s in body["sources"]} == {"resume.md"}
    texts = " ".join(s["text"] for s in body["sources"])
    assert "Acme" in texts and "Docker" in texts  # every part of the document, not a search sample
    prompt = json.loads(chat.calls[-1].request.content)["messages"][1]["content"]
    assert prompt.startswith("The sources below are the complete text of: Jane Doe Resume.")
    assert body["idk"] is False


def test_broad_question_on_big_document_gets_an_overview(env, router):
    env.setenv("WHOLE_DOC_CHUNKS", "3")
    env.setenv("OVERVIEW_CHUNKS", "4")
    get_settings.cache_clear()
    big = "# Handbook\n\n" + "\n\n".join(f"## Topic {i}\n\n" + f"Rule {i} text. " * 80 for i in range(12))
    mock_chat(router, "Overview [1].")
    from app.main import app
    with TestClient(app) as c:
        doc_id = upload(c, "handbook.md", big.encode())
        body = c.post("/ask", json={"question": "summarize this document", "document_ids": [doc_id]}).json()
        assert body["retrieval"]["scope"] == "overview" and len(body["sources"]) == 4
        sections = [s["section"] for s in body["sources"]]
        assert sections[0].endswith("Topic 0") and sections[-1].endswith("Topic 11")  # spread start to end
        specific = c.post("/ask", json={"question": "What is rule 7?", "document_ids": [doc_id]}).json()
        assert specific["retrieval"]["scope"] == "search"
        assert {s["source"] for s in specific["sources"]} == {"handbook.md"}


def test_cut_off_answers_are_flagged(client, router):
    upload_samples(client)
    router.post(f"{OLLAMA}/api/chat").respond(json={
        "model": "llama-test", "message": {"content": "A very long answer that stops mid"}, "done": True,
        "done_reason": "length", "prompt_eval_count": 10, "eval_count": 1500})
    body = client.post("/ask", json={"question": "How often are backups taken?"}).json()
    assert body["truncated"] is True
    sent = json.loads(router.routes[-1].calls[0].request.content)
    assert sent["options"]["num_predict"] == 1500  # longer default answer limit


def test_unknown_document_id_answers_idk(client, router):
    upload_samples(client)
    chat = mock_chat(router, "should not be called")
    body = client.post("/ask", json={"question": "anything", "document_ids": [99999]}).json()
    assert body["idk"] is True and not chat.called


# ---- Langfuse tracing ----------------------------------------------------------

class FakeObs:
    """Stands in for a Langfuse span/generation: records what DocuMind sends."""

    def __init__(self, name, as_type, **fields):
        self.name, self.as_type, self.fields, self.children, self.ended = name, as_type, dict(fields), [], False

    def start_observation(self, *, name, as_type="span", **fields):
        child = FakeObs(name, as_type, **fields)
        self.children.append(child)
        return child

    def update(self, **fields):
        self.fields.update(fields)

    def end(self, **_):
        self.ended = True


class FakeLangfuse:
    def __init__(self, broken=False):
        self.traces, self.broken = [], broken

    def start_observation(self, *, name, as_type="span", **fields):
        if self.broken:
            raise RuntimeError("langfuse is down")
        t = FakeObs(name, as_type, **fields)
        self.traces.append(t)
        return t

    def shutdown(self):
        pass


def test_tracing_is_off_without_keys(env):
    from app.tracing import Tracer
    t = Tracer(get_settings())
    assert not t.enabled
    obs = t.trace("ask", input="q")  # every call is a harmless no-op
    obs.child("answer", "generation").end(output="a")
    obs.fail("x")


def test_ask_is_traced_step_by_step(env, router):
    env.setenv("QUERY_REWRITE", "true")
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()

    def anthropic(request):
        body = json.loads(request.content)
        if body["model"] == "claude-haiku-5-5":
            return respx.MockResponse(200, json={"model": "claude-haiku-5-5", "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "output_tokens": 30},
                "content": [{"type": "text", "text": '{"queries": ["data backup frequency retention"]}'}]})
        return respx.MockResponse(200, json={"model": "claude-sonnet-5-5", "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 50},
            "content": [{"type": "text", "text": "Backups run every 6 hours [1]."}]})

    router.post("https://api.anthropic.com/v1/messages").mock(side_effect=anthropic)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        fake = FakeLangfuse()
        c.app.state.tracer.client = fake
        r = c.post("/ask", json={"question": "how often r snapshots", "provider": "anthropic"})
    assert r.status_code == 200, r.text
    (trace,) = fake.traces
    assert trace.name == "ask" and trace.ended and trace.fields["input"]["question"] == "how often r snapshots"
    assert [ch.name for ch in trace.children] == ["query-rewrite", "retrieval", "answer"]
    rewrite, retrieval, answer = trace.children
    assert rewrite.as_type == answer.as_type == "generation" and retrieval.as_type == "retriever"
    assert all(ch.ended for ch in trace.children)
    assert rewrite.fields["output"] == ["data backup frequency retention"]
    assert rewrite.fields["model"] == "claude-haiku-5-5"
    assert rewrite.fields["usage_details"] == {"input": 200, "output": 30}
    assert answer.fields["model"] == "claude-sonnet-5-5"
    assert answer.fields["usage_details"] == {"input": 1000, "output": 50}
    assert answer.fields["cost_details"]["total"] == round(1000 * 2 / 1e6 + 50 * 10 / 1e6, 6)
    assert len(retrieval.fields["output"]) == 5 and retrieval.fields["output"][0]["source"]
    assert trace.fields["output"]["idk"] is False
    assert trace.fields["metadata"]["cost_usd"] == r.json()["usage"]["cost_usd"]  # rewrite + answer


def test_tracing_failures_never_break_answers(client, router):
    upload_samples(client)
    client.app.state.tracer.client = FakeLangfuse(broken=True)
    mock_chat(router, "Annual plans can be refunded within 30 days [1].")
    assert client.post("/ask", json={"question": "refund on annual plan?"}).status_code == 200
    r = client.post("/ask", json={"question": "refund on annual plan?", "stream": True})
    assert r.status_code == 200 and "[DONE]" in r.text


def test_model_errors_are_marked_in_the_trace(client, router):
    upload_samples(client)
    fake = FakeLangfuse()
    client.app.state.tracer.client = fake
    router.post(f"{OLLAMA}/api/chat").respond(500, json={"error": "model crashed"})
    assert client.post("/ask", json={"question": "refund on annual plan?"}).status_code >= 500
    (trace,) = fake.traces
    assert trace.ended and trace.fields["level"] == "ERROR"
    assert trace.children[-1].name == "answer" and trace.children[-1].fields["level"] == "ERROR"


# ---- Groq ----------------------------------------------------------------------

GROQ = "https://api.groq.com/openai/v1/chat/completions"


def test_groq_answers_for_free_and_streams_with_usage(env, router):
    env.setenv("GROQ_API_KEY", "gsk-test")
    env.setenv("QUERY_REWRITE", "true")
    get_settings.cache_clear()
    seen = []

    def groq(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer gsk-test"
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": "Backups run "}, "finish_reason": None}]},
                      {"choices": [{"delta": {"content": "every 6 hours [1]."}, "finish_reason": "stop"}],
                       "x_groq": {"usage": {"prompt_tokens": 900, "completion_tokens": 9}}}]
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return respx.MockResponse(200, text=text, headers={"content-type": "text/event-stream"})
        return respx.MockResponse(200, json={"model": body["model"], "usage": {"prompt_tokens": 900, "completion_tokens": 9},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Backups run every 6 hours 【1†L3-L4】."}}]})

    router.post(GROQ).mock(side_effect=groq)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        assert "groq" in [p["name"] for p in c.get("/providers").json() if p["configured"]]
        body = c.post("/ask", json={"question": "how often are backups?", "provider": "groq"}).json()
        assert body["provider"] == "groq" and body["model"] == "openai/gpt-oss-120b"
        # rewrite + answer, both on the free tier
        assert body["usage"] == {"input_tokens": 1800, "output_tokens": 18, "cost_usd": 0.0}
        assert body["citations"] and body["idk"] is False
        assert body["answer"] == "Backups run every 6 hours [1]."  # gpt-oss citation style normalized
        r = c.post("/ask", json={"question": "how often are backups?", "provider": "groq", "stream": True})
        done = [json.loads(l[5:]) for l in r.text.splitlines() if l.startswith("data: {") and '"done"' in l][-1]
        assert done["usage"]["input_tokens"] == 1800 and done["usage"]["output_tokens"] == 18
    assert "stream_options" not in seen[-1]  # Groq reports streaming usage in x_groq instead
    assert seen[0]["model"] == "openai/gpt-oss-20b"  # the small model rewrites the question


def test_gpt_oss_citations_are_normalized():
    from app.rag.answer import normalize_citations
    assert normalize_citations("90 days【2†L13-L16】 and 30 days【1, 3】 [4]") == "90 days[2] and 30 days[1, 3] [4]"


def test_groq_tools_and_busy_free_tier(env, router):
    env.setenv("GROQ_API_KEY", "gsk-test")
    get_settings.cache_clear()
    replies = iter([
        {"model": "llama-3.3-70b-versatile", "usage": {"prompt_tokens": 50, "completion_tokens": 10},
         "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
             {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "6*7"}'}}]}}]},
        {"model": "llama-3.3-70b-versatile", "usage": {"prompt_tokens": 70, "completion_tokens": 5},
         "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "42"}}]},
    ])
    route = router.post(GROQ).mock(side_effect=lambda req: respx.MockResponse(200, json=next(replies)))
    from app.main import app
    with TestClient(app) as c:
        r = c.post("/chat", json={"provider": "groq", "use_tools": True,
                                  "messages": [{"role": "user", "content": "6 times 7?"}]})
        assert r.status_code == 200 and r.json()["content"] == "42", r.text
        assert r.json()["tool_calls"][0]["result"] == "42"
        route.side_effect = lambda req: respx.MockResponse(429, json={"error": {"message": "Rate limit reached for model"}})
        r = c.post("/chat", json={"provider": "groq", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429 and r.headers["Retry-After"] == "30"
    assert "try again in a minute" in r.json()["error"]["message"]


# ---- private uploads -----------------------------------------------------------

ALICE = {"X-DocuMind-Session": "alice-" + "a" * 26}
BOB = {"X-DocuMind-Session": "bob-" + "b" * 28}
SECRET = "Zanzibarquokka salary letter: my salary is 91,000 dollars a year."


@pytest.fixture
def private_client(env, router):
    """A public deployment: the sample docs are the shared library, visitors upload privately."""
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)  # ingested by the owner, before private mode: the shared library
    env.setenv("UPLOADS_PRIVATE", "true")
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c


def upload_private(c, headers, name="notes.md", text=SECRET):
    return c.post("/documents", headers=headers, files=[("files", (name, text.encode()))])


def test_private_uploads_are_invisible_to_other_visitors(private_client, router):
    c = private_client
    r = upload_private(c, ALICE)
    assert r.status_code == 200 and r.json()[0]["status"] == "added", r.text
    alice_doc = r.json()[0]["document_id"]
    shared = {d["id"] for d in c.get("/documents").json()}  # no session: the shared library only
    assert alice_doc not in shared and len(shared) == 6

    mine = [d for d in c.get("/documents", headers=ALICE).json() if d["private"]]
    assert [(d["id"], d["source"]) for d in mine] == [(alice_doc, "notes.md")] and mine[0]["expires_at"]
    assert not any(d["private"] for d in c.get("/documents", headers=BOB).json())
    health = c.get("/health").json()
    assert health["uploads_private"] and health["private_uploads"]["max_files"] == 3
    shared_chunks = sum(d["chunks"] for d in c.get("/documents").json())
    assert health["chunks"] == shared_chunks  # Alice's upload isn't counted for everyone to see

    # Search: Alice finds her own text, Bob (or anyone without a session) never does
    hit = c.post("/search", headers=ALICE, json={"query": "zanzibarquokka salary", "mode": "keyword"}).json()
    assert hit and hit[0]["source"] == "notes.md"  # shown without the private prefix
    for who in (BOB, {}):
        found = c.post("/search", headers=who, json={"query": "zanzibarquokka salary", "mode": "keyword"}).json()
        assert all("Zanzibarquokka" not in h["text"] for h in found)
        vec = c.post("/search", headers=who, json={"query": SECRET, "mode": "vector", "top_k": 20}).json()
        assert all(h["document_id"] != alice_doc for h in vec)

    # Asking about Alice's document, or deleting it, is "not found" for Bob
    mock_chat(router, "Your salary is 91,000 dollars [1].")
    assert c.post("/ask", headers=BOB, json={"question": "salary?", "document_ids": [alice_doc]}).status_code == 404
    assert c.post("/search", headers=BOB, json={"query": "salary", "document_ids": [alice_doc]}).status_code == 404
    assert c.delete(f"/documents/{alice_doc}", headers=BOB).status_code == 404
    body = c.post("/ask", headers=ALICE, json={"question": "what is my salary?", "document_ids": [alice_doc]}).json()
    assert body["citations"][0]["source"] == "notes.md"

    # Nobody can delete the shared library; Alice can delete her own file
    assert c.delete(f"/documents/{min(shared)}", headers=ALICE).status_code == 404
    assert c.delete(f"/documents/{alice_doc}", headers=ALICE).status_code == 200
    assert not any(d["private"] for d in c.get("/documents", headers=ALICE).json())


def test_same_file_name_from_two_visitors_doesnt_collide(private_client):
    a = upload_private(private_client, ALICE, "resume.pdf.md", "Alice resume: Python developer.").json()[0]
    b = upload_private(private_client, BOB, "resume.pdf.md", "Bob resume: Java developer.").json()[0]
    assert a["status"] == b["status"] == "added" and a["document_id"] != b["document_id"]
    names = [d["source"] for d in private_client.get("/documents", headers=ALICE).json() if d["private"]]
    assert names == ["resume.pdf.md"]


def test_private_upload_limits(env, router, private_client):
    c = private_client
    assert upload_private(c, {}).status_code == 400  # no session: can't upload privately
    assert upload_private(c, {"X-DocuMind-Session": "short"}).status_code == 400  # not a valid session token
    env.setenv("PRIVATE_UPLOADS_PER_SESSION", "1")
    env.setenv("PRIVATE_UPLOAD_MAX_CHUNKS", "2")
    env.setenv("PRIVATE_UPLOAD_MAX_MB", "1")
    get_settings.cache_clear()
    embed_calls = router.routes[0].call_count
    long_text = "\n\n".join(f"Section {i}. " + "word " * 300 for i in range(10))
    r = upload_private(c, ALICE, "long.md", long_text)
    assert r.status_code == 400 and "too long" in r.json()["detail"]["results"][0]["error"]
    assert router.routes[0].call_count == embed_calls  # refused before paying for embeddings
    r = upload_private(c, ALICE, "big.md", "x" * (1024 * 1024 + 10))
    assert "larger than 1 MB" in r.json()["detail"]["results"][0]["error"]
    assert upload_private(c, ALICE).json()[0]["status"] == "added"
    r = upload_private(c, ALICE, "second.md", "Another short note.")
    assert "remove one first" in r.json()["detail"]["results"][0]["error"]


def test_private_uploads_expire(private_client):
    c = private_client
    doc = upload_private(c, ALICE).json()[0]["document_id"]
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("UPDATE documents SET expires_at = now() - interval '1 minute' WHERE id = %s", (doc,))
    assert not any(d["private"] for d in c.get("/documents", headers=ALICE).json())  # hidden at once
    hits = c.post("/search", headers=ALICE, json={"query": "zanzibarquokka", "mode": "keyword"}).json()
    assert all("Zanzibarquokka" not in h["text"] for h in hits)
    assert upload_private(c, ALICE, "other.md", "A fresh note about llamas.").json()[0]["status"] == "added"  # cleans up
    with psycopg.connect(TEST_DB) as conn:
        assert conn.execute("SELECT count(*) FROM documents WHERE id = %s", (doc,)).fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM chunks WHERE document_id = %s", (doc,)).fetchone()[0] == 0


def test_private_upload_text_stays_out_of_traces(private_client, router):
    c = private_client
    doc = upload_private(c, ALICE).json()[0]["document_id"]
    fake = FakeLangfuse()
    c.app.state.tracer.client = fake
    mock_chat(router, "Your salary is 91,000 dollars [1].")
    assert c.post("/ask", headers=ALICE, json={"question": "my salary?", "document_ids": [doc]}).status_code == 200
    (trace,) = fake.traces
    answer = trace.children[-1]
    assert answer.fields["input"] == answer.fields["output"] == "[omitted: private upload]"
    assert trace.fields["output"]["answer"] == "[omitted: private upload]"
    assert "91,000" not in json.dumps([trace.fields, *[ch.fields for ch in trace.children]], default=str)


# ---- web search fallback --------------------------------------------------------

ANTHROPIC = "https://api.anthropic.com/v1/messages"


def web_reply(text_blocks, searches=1, stop="end_turn", results=None):
    """A Claude response that used web search, shaped like the documented API response."""
    url = "https://www.uscis.gov/processing-times"
    content = [{"type": "text", "text": "I'll search official sites."},
               {"type": "server_tool_use", "id": "srv_1", "name": "web_search",
                "input": {"query": "I-485 processing time"}},
               {"type": "web_search_tool_result", "tool_use_id": "srv_1",
                "content": results if results is not None else [
                    {"type": "web_search_result", "url": url, "title": "Check Case Processing Times",
                     "encrypted_content": "x", "page_age": "December 1, 2026"}]}]
    content += text_blocks
    return {"model": "claude-sonnet-5-5", "stop_reason": stop, "content": content,
            "usage": {"input_tokens": 5000, "output_tokens": 200, "server_tool_use": {"web_search_requests": searches}}}


def cite(text, url="https://www.uscis.gov/processing-times", title="Check Case Processing Times"):
    return {"type": "text", "text": text, "citations": [
        {"type": "web_search_result_location", "url": url, "title": title, "encrypted_index": "e",
         "cited_text": "Processing times..."}]}


def test_web_search_answers_from_official_sites_with_sources(env, router):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    sent = []

    def anthropic(request):
        sent.append(json.loads(request.content))
        return respx.MockResponse(200, json=web_reply([
            {"type": "text", "text": "Based on the results, "},
            cite("USCIS publishes processing times by form and office on its website."),
            {"type": "text", "text": " Times change often."}]))

    router.post(ANTHROPIC).mock(side_effect=anthropic)
    from app.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["web_search"] is True
        r = c.post("/ask/web", json={"question": "What is the I-485 processing time?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["found"] is True and body["searches"] == 1 and body["queries"] == ["I-485 processing time"]
    assert body["answer"] == ("Based on the results, USCIS publishes processing times by form and office on its "
                              "website. [1] Times change often.")  # "I'll search…" before the search is dropped
    assert body["sources"] == [{"number": 1, "url": "https://www.uscis.gov/processing-times",
                                "title": "Check Case Processing Times", "page_age": "December 1, 2026"}]
    assert body["usage"]["cost_usd"] == round(5000 * 2 / 1e6 + 200 * 10 / 1e6 + 0.01, 6)  # tokens + 1 search
    tool = sent[0]["tools"][0]
    assert tool["type"] == "web_search_20250305" and tool["max_uses"] == 2
    assert "uscis.gov" in tool["allowed_domains"] and "temperature" not in sent[0]


def test_web_search_says_so_when_official_sites_dont_answer(env, router):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    router.post(ANTHROPIC).respond(json=web_reply(
        [{"type": "text", "text": "I couldn't find this on official websites."}], results=[]))
    from app.main import app
    with TestClient(app) as c:
        body = c.post("/ask/web", json={"question": "Who won the Super Bowl in 2024?"}).json()
    assert body["found"] is False and body["sources"] == [] and body["answer"].startswith("I couldn't find")


def test_web_search_continues_a_paused_turn_and_has_a_daily_cap(env, router):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    env.setenv("WEB_SEARCH_PER_DAY", "1")
    get_settings.cache_clear()
    replies = iter([web_reply([], stop="pause_turn"),
                    {"model": "claude-sonnet-5-5", "stop_reason": "end_turn",
                     "usage": {"input_tokens": 100, "output_tokens": 20, "server_tool_use": {"web_search_requests": 1}},
                     "content": [cite("Fees are listed on the USCIS fee schedule.", "https://www.uscis.gov/fees", "Fees")]}])
    route = router.post(ANTHROPIC).mock(side_effect=lambda req: respx.MockResponse(200, json=next(replies)))
    from app.main import app
    with TestClient(app) as c:
        body = c.post("/ask/web", json={"question": "What is the I-765 fee?"}).json()
        assert body["found"] and body["searches"] == 2 and body["sources"][0]["url"] == "https://www.uscis.gov/fees"
        second = json.loads(route.calls[1].request.content)["messages"]
        assert second[-1]["role"] == "assistant"  # the paused turn was sent back to finish
        r = c.post("/ask/web", json={"question": "Again?"})
    assert r.status_code == 429 and "web searches are used up" in r.json()["detail"]


def test_web_search_needs_claude(client):
    assert client.get("/health").json()["web_search"] is False
    assert client.post("/ask/web", json={"question": "anything"}).status_code == 503


# ---- OPT timeline ----------------------------------------------------------------

from datetime import date as _date  # noqa: E402

from app.timeline import RULES, add_months, opt_timeline  # noqa: E402


def test_add_months_handles_month_ends():
    assert add_months(_date(2027, 1, 31), 1) == _date(2027, 2, 28)
    assert add_months(_date(2027, 5, 15), 14) == _date(2028, 7, 15)
    assert add_months(_date(2028, 2, 29), 12) == _date(2029, 2, 28)


def test_opt_timeline_dates_follow_the_manuals_rules():
    m = {x.key: x for x in opt_timeline(_date(2027, 5, 15), opt_start=_date(2027, 6, 1),
                                         dso_recommendation=_date(2027, 4, 1), today=_date(2027, 3, 1))}
    assert (m["opt_window"].date, m["opt_window"].end) == ("2027-02-14", "2027-07-14")  # -90 / +60 days
    assert m["dso_30"].date == "2027-05-01"
    assert m["start_60"].date == "2027-07-14"
    assert m["within_14"].date == "2028-07-15"
    assert m["twelve_months"].date == "2028-05-31" and m["twelve_months"].estimated  # 12 months from the start
    assert m["grace_60"].date == "2028-07-30"
    assert m["unemployment_90"].page == 471 and "stem_start" not in m
    assert m["opt_window"].status == "now" and m["opt_window"].days_away == 135  # days left in the window
    assert m["grace_60"].status == "upcoming"
    for x in m.values():  # every date carries its rule, quoted, with the page
        assert (x.page, x.quote) == RULES[x.key]


def test_stem_and_cap_gap_timeline():
    m = {x.key: x for x in opt_timeline(_date(2027, 5, 15), stem=True, opt_start=_date(2027, 6, 1),
                                         opt_end=_date(2028, 5, 31), h1b_start_year=2028, today=_date(2028, 4, 1))}
    assert not m["twelve_months"].estimated  # the EAD's real end date was given
    assert (m["stem_window"].date, m["stem_window"].end) == ("2028-03-02", "2028-05-31")
    assert (m["stem_start"].date, m["stem_start"].end) == ("2028-06-01", "2030-05-31")  # 24 months
    assert m["grace_60"].date == "2030-07-30"  # 60 days after the STEM EAD
    assert "unemployment_150" in m and "unemployment_90" not in m
    assert "cap_gap" not in m  # STEM runs past October 1, 2028: no cap-gap needed
    no_stem = {x.key: x for x in opt_timeline(_date(2027, 5, 15), opt_end=_date(2028, 5, 31), h1b_start_year=2028)}
    assert no_stem["cap_gap"].date == "2028-10-01" and no_stem["cap_gap"].page == 480


def test_timeline_endpoint(client):
    r = client.post("/timeline", json={"program_end": "2027-05-15", "stem": True, "opt_start": "2027-06-01",
                                       "today": "2027-03-01"})
    assert r.status_code == 200, r.text
    items = r.json()
    assert items[0]["key"] == "opt_window" and items[0]["status"] == "now"
    assert [i["date"] for i in items] == sorted(i["date"] for i in items)
    assert all(i["quote"] and i["page"] for i in items)
    bad = client.post("/timeline", json={"program_end": "2027-05-15", "opt_start": "2027-06-01", "opt_end": "2027-01-01"})
    assert bad.status_code == 422


def test_eval_threshold_fails_the_run_for_ci(client, router, tmp_path):
    """--min-correct makes run_evals exit non-zero when answers get worse (how CI catches regressions)."""
    sys.path.insert(0, str(ROOT / "evals"))
    import run_evals
    upload_samples(client)
    verdict = {"correct": True}

    def chat(request):
        text = json.loads(request.content)["messages"][-1]["content"]
        reply = json.dumps({**verdict, "reason": "x"}) if text.startswith("You are grading") else "Refunds [1]."
        return respx.MockResponse(200, json={"model": "m", "message": {"content": reply}, "done": True,
                                             "prompt_eval_count": 10, "eval_count": 5})

    router.post(f"{OLLAMA}/api/chat").mock(side_effect=chat)
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text("\n".join(json.dumps({"id": f"q{i}", "question": "Can I get a refund?", "expected_answer": "30 days",
                                              "expected_sources": ["billing-and-refunds.md"], "answerable": True})
                                  for i in range(3)))
    args = ["--api", "http://testserver", "--set", str(eval_set), "--out", str(tmp_path / "r.md"), "--min-correct", "0.8"]
    real_client = run_evals.httpx.Client
    run_evals.httpx.Client = lambda **kw: client
    try:
        assert run_evals.main(args) == 0
        verdict["correct"] = False  # the answers got worse
        assert run_evals.main(args) == 1
    finally:
        run_evals.httpx.Client = real_client


def test_smoke_set_is_a_subset_of_the_uscis_set():
    full = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "evals" / "uscis_eval_set.jsonl").read_text().splitlines()}
    smoke = [json.loads(l) for l in (ROOT / "evals" / "smoke_set.jsonl").read_text().splitlines()]
    assert len(smoke) == 10 and all(full[s["id"]] == s for s in smoke)
    assert sum(not s["answerable"] for s in smoke) == 2


# ---- self-check and the "auto" route ----------------------------------------------

from app.verify import split_sentences  # noqa: E402


def test_split_sentences_keeps_answer_text_for_highlighting():
    answer = ("Annual plans can be refunded within 30 days [1]. Monthly plans can't be refunded [2].\n\n"
              "- **Exception:** EU customers get 14 days [3].\n# Heading\nOK.")
    assert split_sentences(answer) == ["Annual plans can be refunded within 30 days [1].",
                                       "Monthly plans can't be refunded [2].",
                                       "**Exception:** EU customers get 14 days [3]."]


def fake_models(router, *, groq_answer="Refunds take 30 days [1].", checks=(), claude_answer="Refunds: 30 days [1].",
                groq_status=200):
    """Groq answers; Claude either checks an answer (Haiku, VERIFY_PROMPT) or answers (Sonnet)."""
    verdicts = iter(checks)
    calls = {"groq": 0, "check": 0, "claude": 0}

    def groq(request):
        calls["groq"] += 1
        if groq_status != 200:
            return respx.MockResponse(groq_status, json={"error": {"message": "Rate limit reached"}})
        return respx.MockResponse(200, json={"model": "openai/gpt-oss-120b", "usage": {"prompt_tokens": 900, "completion_tokens": 30},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": groq_answer}}]})

    def anthropic(request):
        body = json.loads(request.content)
        text = body["messages"][-1]["content"]
        if text.startswith("You check an answer"):
            calls["check"] += 1
            reply, model, tin = json.dumps(next(verdicts)), "claude-haiku-5-5", 1000
        else:
            calls["claude"] += 1
            reply, model, tin = claude_answer, "claude-sonnet-5-5", 1000
        return respx.MockResponse(200, json={"model": model, "stop_reason": "end_turn",
                                             "usage": {"input_tokens": tin, "output_tokens": 40},
                                             "content": [{"type": "text", "text": reply}]})

    router.post(GROQ).mock(side_effect=groq)
    router.post(ANTHROPIC).mock(side_effect=anthropic)
    return calls


@pytest.fixture
def two_models(env):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    env.setenv("GROQ_API_KEY", "gsk-test")
    get_settings.cache_clear()


HAIKU_CHECK = round(1000 * 0.10 / 1e6 + 40 * 0.50 / 1e6, 6)
SONNET_ANSWER = round(1000 * 2 / 1e6 + 40 * 10 / 1e6, 6)


def test_auto_keeps_the_free_answer_when_the_check_passes(two_models, router):
    calls = fake_models(router, checks=[{"unsupported": [], "missing": []}])
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "refund on annual plan?", "provider": "auto"}).json()
    assert body["provider"] == "groq" and body["route"]["escalated"] is False
    assert body["verification"]["checked"] and body["verification"]["ok"]
    assert calls == {"groq": 1, "check": 1, "claude": 0}
    assert body["usage"]["cost_usd"] == HAIKU_CHECK  # the answer was free; only the check cost anything


def test_auto_escalates_when_the_check_finds_a_missing_condition(two_models, router):
    calls = fake_models(router, checks=[{"unsupported": [], "missing": ["Monthly plans can't be refunded."]},
                                        {"unsupported": [], "missing": []}])
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "refund on annual plan?", "provider": "auto"}).json()
    assert body["provider"] == "anthropic" and body["answer"] == "Refunds: 30 days [1]."
    route = body["route"]
    assert route["escalated"] and "missed a condition" in route["why"]
    assert [st["provider"] for st in route["steps"]] == ["groq", "anthropic"] and route["steps"][0]["check"] == "failed"
    assert calls == {"groq": 1, "check": 2, "claude": 1}
    assert body["usage"]["cost_usd"] == round(2 * HAIKU_CHECK + SONNET_ANSWER, 6)


def test_auto_goes_straight_to_claude_when_the_free_tier_is_busy(two_models, router):
    calls = fake_models(router, groq_status=429, checks=[{"unsupported": [], "missing": []}])
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        r = c.post("/ask", json={"question": "refund on annual plan?", "provider": "auto", "stream": True})
    events = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
    done = events[-1]
    assert events[0]["type"] == "sources" and events[1] == {"type": "delta", "delta": "Refunds: 30 days [1]."}
    assert done["provider"] == "anthropic" and done["route"]["why"] == "the free model was busy"
    assert calls["groq"] == 1 and calls["claude"] == 1


def test_verify_flags_unsupported_sentences_on_a_normal_answer(env, router):
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    fake_models(router, claude_answer="Refunds take 30 days [1]. Refunds are paid in gold bars [2].",
                checks=[{"unsupported": [2], "missing": []}])
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "refund?", "provider": "anthropic", "verify": True}).json()
        plain = c.post("/ask", json={"question": "refund?", "provider": "anthropic"}).json()
    v = body["verification"]
    assert v["checked"] and not v["ok"] and v["unsupported"] == ["Refunds are paid in gold bars [2]."]
    assert body["usage"]["cost_usd"] == round(SONNET_ANSWER + HAIKU_CHECK, 6)
    assert plain["verification"] is None  # off unless asked for (or VERIFY_ANSWERS=true)


def test_auto_needs_claude(client):
    r = client.post("/ask", json={"question": "anything", "provider": "auto"})
    assert r.status_code == 400 and "needs" in r.json()["detail"]


def test_streamed_answers_get_checked_after_they_finish(env, router):
    env.setenv("VERIFY_ANSWERS", "true")
    get_settings.cache_clear()
    env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    get_settings.cache_clear()
    upload_ok = []

    def anthropic(request):
        body = json.loads(request.content)
        if body["messages"][-1]["content"].startswith("You check an answer"):
            return respx.MockResponse(200, json={"model": "claude-haiku-5-5", "stop_reason": "end_turn",
                                                 "usage": {"input_tokens": 1000, "output_tokens": 40},
                                                 "content": [{"type": "text", "text": '{"unsupported": [], "missing": []}'}]})
        events = [{"type": "message_start", "message": {"usage": {"input_tokens": 1000}}},
                  {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Refunds take 30 days [1]."}},
                  {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 40}},
                  {"type": "message_stop"}]
        return respx.MockResponse(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events),
                                  headers={"content-type": "text/event-stream"})

    router.post(ANTHROPIC).mock(side_effect=anthropic)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        r = c.post("/ask", json={"question": "refund?", "provider": "anthropic", "stream": True})
    done = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")][-1]
    assert done["type"] == "done" and done["verification"]["checked"] and done["verification"]["ok"]
    assert done["usage"]["cost_usd"] == round(SONNET_ANSWER + HAIKU_CHECK, 6)


def test_auto_rewrites_the_question_with_claude_even_when_the_free_tier_is_busy(two_models, env, router):
    """Found by the evals: with the rewrite on Groq, a busy free tier silently turned it off."""
    env.setenv("QUERY_REWRITE", "true")
    get_settings.cache_clear()
    calls = fake_models(router, groq_status=429, checks=[{"unsupported": [], "missing": []}])
    rewrites = []
    original = router.routes[-1].side_effect

    def anthropic(request):
        body = json.loads(request.content)
        if "search queries" in json.dumps(body).lower():
            rewrites.append(body["model"])
            return respx.MockResponse(200, json={"model": body["model"], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "content": [{"type": "text", "text": '{"queries": ["annual plan refund policy"]}'}]})
        return original(request)

    router.routes[-1].side_effect = anthropic
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        body = c.post("/ask", json={"question": "refund on annual plan?", "provider": "auto"}).json()
    assert rewrites == ["claude-haiku-5-5"]  # the rewrite ran on Claude, not on the busy Groq
    assert body["retrieval"]["search_queries"] == ["annual plan refund policy"]
    assert calls["claude"] == 1 and body["provider"] == "anthropic"
