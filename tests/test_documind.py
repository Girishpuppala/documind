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
              "ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": "", "CHUNK_TOKENS": "200"}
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
    assert body["citations"][0]["source"] == body["sources"][0]["source"] == "billing-and-refunds.md"
    assert body["usage"] == {"input_tokens": 100, "output_tokens": 12}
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
    assert done["usage"] == {"input_tokens": 50, "output_tokens": 8}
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

    def rerank(request):
        docs = json.loads(request.content)["documents"]
        # Put whichever passage mentions "Singapore" first
        scores = [(i, 0.99 if "Singapore" in d else 0.01 * i) for i, d in enumerate(docs)]
        return respx.MockResponse(200, json={"results": [{"index": i, "relevance_score": s} for i, s in scores]})

    route = router.post("https://api.cohere.com/v2/rerank").mock(side_effect=rerank)
    from app.main import app
    with TestClient(app) as c:
        upload_samples(c)
        hits = c.post("/search", json={"query": "pricing plans", "top_k": 3}).json()
        assert "Singapore" in hits[0]["text"] and hits[0]["scores"]["rerank"] == 0.99
        assert route.called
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
        hits = c.post("/search", json={"query": "workspace plans", "top_k": 2}).json()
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
