# DocuMind

Ask questions about a set of documents and get answers with citations, plus an eval report that measures how accurate the answers are.

- **One API for three model providers:** Claude, OpenAI or Ollama (free, runs on your PC)
- **Hybrid search:** vector (meaning) search plus Postgres full-text (keyword) search, merged with Reciprocal Rank Fusion
- **Reranking:** the top 20 results are re-scored down to 5 with a local cross-encoder (FlashRank) or Cohere Rerank
- **Citations:** every answer cites numbered sources `[1]`, which link back to the exact passage
- **Evals:** 40 questions measure retrieval hit rate@5, answer correctness (LLM-as-judge) and "I don't know" accuracy
- **Streamlit UI**, Postgres + pgvector, and Docker

> *Demo video and live link: add yours here.*

## How it works

```mermaid
flowchart LR
    Q[Question] --> V[Vector search<br/>pgvector]
    Q --> K[Keyword search<br/>Postgres full-text]
    V --> F[Reciprocal Rank Fusion<br/>top 20]
    K --> F
    F --> R[Rerank<br/>top 20 → 5]
    R --> L[LLM: Claude / OpenAI / Ollama<br/>answer only from sources]
    L --> A[Answer with citations 1, 2…]
```

Ingest goes the other way: **load** (PDF, HTML, Markdown, text) → **clean** → **chunk** (~600 tokens, 12% overlap) → **embed** → **store** in Postgres.

## Quick start (Windows, Docker Desktop)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) running. In Command Prompt:

```cmd
cd documind
copy .env.example .env
docker compose up -d --build
```

The first build downloads a few images and takes several minutes. Then download the two free Ollama models (once):

```cmd
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.2
```

Load the sample documents:

```cmd
docker compose exec api python -m app.rag.ingest data/sample
```

Open **http://localhost:8501** and ask *"Can I get a refund on an annual plan?"*

| Address | What |
|---|---|
| http://localhost:8501 | Streamlit UI |
| http://localhost:8000/docs | API, with a "Try it out" button for every endpoint |

On Mac or Linux the commands are the same, except use `cp .env.example .env`.

> The first question with reranking on downloads the reranker model (~30 MB) from Hugging Face, so it's slower. If you're offline, set `RERANK_PROVIDER=none` in `.env`.

## Use your own documents

The sample set in `data/sample/` describes a made-up company, "Northwind Cloud", so everything works out of the box. Swap in your own documents (the project plan suggests 50+ pages, e.g. USCIS F-1/OPT/H-1B pages, 10-K filings or framework docs):

- **In the UI:** use "Add documents" in the sidebar.
- **From the command line:** put files in a folder under `data/` and run
  ```cmd
  docker compose exec api python -m app.rag.ingest data/my-docs
  ```

Supported: `.pdf`, `.html`, `.htm`, `.md`, `.txt`. Re-ingesting a file with the same name replaces it, and unchanged files are skipped. To start over: `python -m app.rag.ingest --reset data/my-docs`.

Then write your own `evals/eval_set.jsonl` for those documents (see below).

## Using Claude or OpenAI

Add the key to `.env`, then restart with `docker compose up -d`:

```
ANTHROPIC_API_KEY=sk-ant-...
DEFAULT_PROVIDER=anthropic
```

Pick the provider in the UI sidebar, or pass `"provider"` in API requests. These APIs are paid per use and billed separately from ChatGPT/Claude subscriptions. Embeddings stay on Ollama unless you change `EMBED_PROVIDER`.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/ask` | Answer from your documents with citations (`"stream": true` for SSE) |
| POST | `/chat` | Plain chat with any provider (`"stream": true` for SSE) |
| POST | `/search` | Show what retrieval finds, with scores, without calling an LLM |
| GET / POST | `/documents` | List, or upload files (multipart field `files`) |
| DELETE | `/documents/{id}` | Remove a document and its chunks |
| GET | `/providers`, `/health` | Configured providers; status and chunk count |

`POST /ask` body:

```json
{"question": "How often are backups taken?", "provider": "ollama", "rerank": true, "mode": "hybrid", "top_k": 5}
```

The response includes `answer`, `citations` (the sources it actually cited), `sources` (everything it was given), `idk` (true when it said the documents don't cover it), `invalid_citations`, `usage` (tokens) and `latency` (retrieval/generation/total ms).

## Evals

`evals/eval_set.jsonl` has 40 questions about the sample documents, 5 of which the documents can't answer. One per line:

```json
{"id": "q01", "question": "...", "expected_answer": "...", "expected_sources": ["pricing.md"], "answerable": true}
```

Run it while the stack is up:

```cmd
docker compose exec api python evals/run_evals.py --compare
```

`--compare` runs everything twice, without and with reranking, so you can see what reranking adds. Results are written to `evals/results.md` (a markdown table to paste in this README) and `evals/results.jsonl` (every answer).

| Metric | Meaning |
|---|---|
| Retrieval hit rate@5 | An expected source was among the 5 sources given to the model |
| Answer correctness | An LLM judge says the answer matches the expected answer |
| "I don't know" accuracy | It declined exactly when the documents can't answer |
| Answers with citations | Share of answers that cite at least one source |

Useful flags: `--provider anthropic`, `--judge-provider anthropic` (a stronger judge gives more reliable grades), `--limit 5` for a quick check. A small local model like `llama3.2` is a weak judge, so use Claude or OpenAI for grades you'll publish.

**Eval results:** *run the evals and paste the table here.*

## Configuration

Everything is set in `.env`; see `.env.example` for the full list. The most important settings:

| Setting | Default | Notes |
|---|---|---|
| `DEFAULT_PROVIDER` | `ollama` | Used when a request doesn't name one |
| `EMBED_MODEL` / `EMBED_DIM` | `nomic-embed-text` / `768` | Must match each other. Changing them means re-ingesting with `--reset` |
| `RERANK_PROVIDER` | `flashrank` | `flashrank`, `cohere` or `none` |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | `600` / `0.12` | Chunk size and overlap |
| `TOP_K` | `5` | Sources given to the model |
| `DOCUMIND_API_KEY` | empty | When set, the API requires `Authorization: Bearer <key>` |

## Design choices

- **Postgres for everything.** pgvector stores the vectors and Postgres full-text search does the keywords, so there's one database to run, back up and deploy instead of a separate vector store.
- **Reciprocal Rank Fusion** merges the two result lists using only positions, so a keyword score and a cosine similarity never need to be put on the same scale.
- **Keyword search matches any word, not all words.** Postgres' `websearch_to_tsquery` requires every word, which misses too much for natural questions, so the query ORs the words and ranking does the rest.
- **Rerank 20 → 5.** Fusion is fast but rough. A cross-encoder reads the question and passage together, which is more accurate but too slow to run on everything.
- **A fixed "I don't know" sentence** makes declining easy to detect and measure in evals.
- **The prompt forbids outside knowledge** and requires a `[n]` after every factual sentence. Citations are mapped back to sources, and numbers that point nowhere are reported as `invalid_citations`.
- **Re-ingest is idempotent:** a content hash skips unchanged files, and a changed file replaces its old chunks in one transaction.
- **The embedding model is recorded in the database,** and the app refuses to start if it changes, because vectors from different models can't be compared.

## Development (without Docker)

You need Python 3.12+ and a Postgres with pgvector (e.g. just `docker compose up -d db ollama`).

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
set DATABASE_URL=postgresql://postgres:postgres@localhost:5432/documind
set OLLAMA_BASE_URL=http://localhost:11434
uvicorn app.main:app --reload
streamlit run ui/streamlit_app.py
```

The Ollama port isn't published by default. To reach it from your PC, add `ports: ["11434:11434"]` under `ollama` in `docker-compose.yml`.

Tests run against a real Postgres, with model calls mocked:

```cmd
set TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/documind_test
pytest
```

(Create the `documind_test` database first. Tests are skipped if it can't be reached.)

## Troubleshooting

| Problem | Fix |
|---|---|
| `model "nomic-embed-text" not found` | Run the `ollama pull` commands in Quick start |
| API container keeps restarting | `docker compose logs api`. If it mentions an embedding mismatch, you changed `EMBED_MODEL`; change it back or re-ingest with `--reset` |
| Reranker can't load | It downloads from Hugging Face on first use. Check the internet connection, or set `RERANK_PROVIDER=none` |
| Answers are slow | Local models on a CPU are slow. Try a smaller Ollama model, or use Claude/OpenAI |
| UI says it can't reach the API | `docker compose ps` to see whether `api` is running, then check `docker compose logs api` |

## Project layout

```
documind/
  app/main.py            FastAPI routes: /chat, /ask, /search, /documents
  app/llm.py             one interface for Claude, OpenAI, Ollama (+ embeddings)
  app/config.py          settings from .env
  app/db.py              Postgres + pgvector schema and connection pool
  app/rag/ingest.py      load, clean, chunk, embed, store (also a CLI)
  app/rag/retrieve.py    vector + keyword search, fusion
  app/rag/rerank.py      FlashRank / Cohere rerankers
  app/rag/answer.py      grounded prompt, citation parsing, "I don't know" detection
  evals/eval_set.jsonl   40 questions with expected answers
  evals/run_evals.py     hit rate@5, LLM-as-judge correctness, IDK accuracy
  ui/streamlit_app.py    answer + clickable sources, document upload
  data/sample/           sample documents (replace with yours)
  tests/                 end-to-end tests against real Postgres
  Dockerfile, docker-compose.yml
```

## Not built yet (from the project plan)

- Tool calling with a calculator and today's date (week 2)
- Langfuse tracing (week 4). Tokens and latency are already logged and returned on every `/ask`
- Deploying to Render with Supabase/Neon, and rate limiting (week 4)
