# DocuMind

[![Tests](https://github.com/Girishpuppala/documind/actions/workflows/tests.yml/badge.svg)](https://github.com/Girishpuppala/documind/actions/workflows/tests.yml)
[![Evals](https://github.com/Girishpuppala/documind/actions/workflows/evals.yml/badge.svg)](https://github.com/Girishpuppala/documind/actions/workflows/evals.yml)

Ask questions about a set of documents and get answers with citations, plus an eval report that measures how accurate the answers are.

https://github.com/user-attachments/assets/5d39293f-a9e7-4387-a612-281704fac67a

🎬 **80-second walkthrough, with narration** (turn the sound on): the real app recorded live (UI, hybrid search, citations,
private upload). The answer text comes from an offline stand-in for Claude used for the recording; the live site uses Claude.

- **One API for three model providers:** Claude, OpenAI or Ollama (free, runs on your PC)
- **Hybrid search:** vector (meaning) search plus BM25-style keyword search in Postgres, merged with Reciprocal Rank Fusion
- **Understands how people ask:** shorthand like "h1b", "f1" or "i765" becomes "H-1B", "F-1" and "Form I-765", and a small model rewrites casual questions into the documents' own terms before searching
- **Reranking (optional):** the top 20 results can be re-scored down to 5 with a local cross-encoder (FlashRank) or Cohere Rerank. It's off by default because on the USCIS manual it lowered accuracy (see [Evals](#evals))
- **Your OPT dates:** enter your program end date and DocuMind lays out your OPT, STEM OPT, unemployment and cap-gap dates with countdowns. The dates are computed by code, not the model, and each one shows the manual's rule, quoted, with its page
- **Self-check:** a second, fast model checks every answer sentence against the passages it cites, highlights anything the sources don't support, and lists conditions the answer left out
- **Auto route:** answer with a free model first, keep its answer if the self-check passes, and only send the question to Claude if it fails (or the free tier is busy)
- **Evals in CI:** every push runs the test suite; every change to the app on `main` also runs a 10-question answer-quality check against the live database and fails if accuracy drops below 80%
- **Web search fallback:** when the manual doesn't answer, one click searches **official U.S. government sites only** (uscis.gov, state.gov, …) with Claude's web search tool. The result appears in a separate "From official websites" box with links to the exact pages, never mixed into answers from the manual
- **Private uploads on the live site:** visitors can upload their own PDF and ask about it. Each file is visible and searchable only in that visitor's session, is capped at 5 MB / about 60 pages, and is deleted after 6 hours; nobody can change the shared manual
- **Ask about one document:** upload a file and DocuMind switches to asking about just that file (an "Asking about" chip shows it; clear it to search everything). Small documents are read whole, so "what does it say?" or "summarize it" gets a complete answer; broad questions about big documents get passages spread across the whole document
- **Citations:** every answer cites numbered sources `[1]`, which link back to the exact passage and its section (e.g. *Volume 2 › Part F › Chapter 5 › C. F-1 Student Optional Practical Training*)
- **Section-aware:** passages never mix two sections, search knows each passage's heading path, and the model also sees the text just before and after each source
- **Evals:** 40 questions about the USCIS Policy Manual, each checked against the page that states the answer. **98% overall correct, 33 of 34 answerable questions right and 6 of 6 unanswerable ones declined**, at about 1.5¢ and 6 seconds per answer
- **Tool calling:** `/chat` can use a calculator and today's date, with a hand-written tool loop for all three providers
- **Cost and rate limits:** every answer reports tokens, cost in dollars and latency, and public deployments are protected by per-visitor and daily limits
- **Tracing (Langfuse):** each question becomes a trace of its steps (query rewrite, search, answer), each with its model, tokens, cost and timing
- **Clean chat UI** (Streamlit): starter questions, numbered citation chips, source cards that open to the passage with the key sentence highlighted, and settings tucked into menus
- Postgres + pgvector, Docker, and a one-click Render deploy

**▶ Live demo: [documind-ui-fp79.onrender.com](https://documind-ui-fp79.onrender.com)**: ask anything about the 2,840-page USCIS Policy Manual. It runs on free hosting, so the first visit after a quiet spell can take up to a minute to wake up.

**Eval results:** 98% correct on 40 questions (33 of 34 answerable, 6 of 6 "I don't know" cases), every answer cited, about 1.5¢ and 6 s per answer. [Details below](#evals).

## How it works

```mermaid
flowchart LR
    Q[Question] --> W[Fix shorthand<br/>+ rewrite query]
    W --> V[Vector search<br/>pgvector]
    W --> K[BM25-style keyword search<br/>Postgres full-text]
    V --> F[Reciprocal Rank Fusion<br/>top 20]
    K --> F
    F --> R[Rerank<br/>top 20 → 5]
    R --> L[LLM: Claude / OpenAI / Ollama<br/>answer only from sources]
    L --> A[Answer with citations 1, 2…]
```

Ingest goes the other way: **load** (PDF, HTML, Markdown, text) → **clean** (drop repeated page headers and footers, menu text and footnote markers) → **find sections** (Volume › Part › Chapter › section headings) → **chunk** within each section (~600 tokens, 12% overlap) → **embed** the passage with its heading path → **store** in Postgres.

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

When DocuMind's cleaning or chunking improves, files are processed again automatically on the next ingest, even without `--reset`. Don't load both the full Policy Manual and separate chapter PDFs from it: every passage would appear twice in search results.

Then write your own `evals/eval_set.jsonl` for those documents (see below).

## Using Claude or OpenAI

Add the key to `.env`, then restart with `docker compose up -d`:

```
ANTHROPIC_API_KEY=sk-ant-...
DEFAULT_PROVIDER=anthropic
```

Pick the provider in the UI's Settings menu, or pass `"provider"` in API requests. These APIs are paid per use and billed separately from ChatGPT/Claude subscriptions. Embeddings stay on Ollama unless you change `EMBED_PROVIDER`.

### Groq (free tier)

[Groq](https://console.groq.com) runs open models very fast through an OpenAI-compatible API, and its free tier needs no card:

```
GROQ_API_KEY=gsk_...
DEFAULT_PROVIDER=groq            # optional: make it the default
GROQ_DEFAULT_MODEL=openai/gpt-oss-120b
```

DocuMind answers with OpenAI's open-weight **gpt-oss-120b** and rewrites questions with the smaller **gpt-oss-20b** (a separate rate-limit bucket). Which models a Groq account can use varies (on mine, the Llama models weren't available), so `GROQ_DEFAULT_MODEL` lets you pick another. gpt-oss cites sources as `【2†L13-L16】`, so DocuMind turns that into `[2]`.

Answers cost $0 on the free tier and are fast (about 1.5 s end to end versus about 6 s with Claude). Set `GROQ_FREE_TIER=false` and `MODEL_PRICES` on a paid plan. The catch is the free tier's tokens-per-minute and per-day limits: each question sends about 3–5K tokens of sources, so expect roughly one question a minute and a few dozen a day. When the limit is hit, DocuMind says "the model is busy, try again in a minute" instead of failing. Embeddings stay on OpenAI or Ollama (Groq doesn't offer them).

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/ask` | Answer from your documents with citations (`"stream": true` for SSE) |
| POST | `/chat` | Plain chat with any provider (`"stream": true` for SSE, `"use_tools": true` for tools) |
| POST | `/search` | Show what retrieval finds, with scores, without calling an LLM |
| GET / POST | `/documents` | List, or upload files (multipart field `files`) |
| DELETE | `/documents/{id}` | Remove a document and its chunks |
| GET | `/providers`, `/health` | Configured providers; status and chunk count |

`POST /ask` and `POST /search` take an optional `"document_ids": [3]` to answer from specific documents only (ids come from `GET /documents`).

`POST /ask` body:

```json
{"question": "How often are backups taken?", "provider": "ollama", "rerank": true, "mode": "hybrid", "top_k": 5}
```

The response includes `answer`, `citations` (the sources it actually cited), `sources` (everything it was given), `idk` (true when it said the documents don't cover it), `invalid_citations`, `usage` (tokens and `cost_usd`) and `latency` (retrieval/generation/total ms).

## Tool calling

`POST /chat` with `"use_tools": true` lets the model use two tools:

- **calculator**: exact arithmetic (`+ - * / // % **`, `sqrt`, `round`, `abs`, `min`, `max`). It parses the expression safely and never uses `eval()`.
- **get_current_date**: today's date, weekday and time in any time zone.

```json
{"provider": "anthropic", "use_tools": true,
 "messages": [{"role": "user", "content": "How many days are left until December 31?"}]}
```

The response lists every tool the model called in `tool_calls`, with its arguments and result. The tool loop is written by hand in `app/tools.py` (no SDK helper): send the tools → the model asks for one → run it → send the result back → repeat (at most 5 steps). Claude, OpenAI and Ollama each format tool calls differently, so there's a small adapter per provider. If a tool fails (like dividing by zero), the error goes back to the model so it can recover. Tools don't work with streaming.

## Cost and rate limits

Every `/chat` and `/ask` response includes `usage.cost_usd`, worked out from token counts and the prices in `app/config.py`, which were checked against the official pricing pages in December 2026. Ollama is always free. The UI shows cost, tokens and latency under each answer, the API logs them, and the evals report average cost per question.

With Claude Sonnet 5.5, a typical `/ask` (5 sources of about 600 tokens each, plus a short answer) costs roughly a cent. If prices change, set `MODEL_PRICES` in `.env`.

Rate limits are off by default for local use, and on in the Render setup:

| Setting | Render value | What it limits |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | 5 | Questions per visitor per minute |
| `RATE_LIMIT_PER_DAY` | 30 | Questions per visitor per day |
| `RATE_LIMIT_GLOBAL_PER_DAY` | 300 | All visitors together: a hard cap on daily spend |
| `UPLOADS_ENABLED` + `UPLOADS_PRIVATE` | true + true | Visitors upload privately; nobody can touch the shared manual (see "Private uploads") |

Over a limit, the API answers `429` with a `Retry-After` header. The UI passes each visitor's IP to the API, so limits apply per person, not to the UI server as a whole.

## Evals

`evals/uscis_eval_set.jsonl` has 40 questions about the 2,840-page USCIS Policy Manual: 34 whose answers are in it and 6 it can't answer (processing times, consulate wait times, the Super Bowl). Each answerable question lists every page that states the fact, found by searching the manual's text, not by eye:

```json
{"id": "u18", "question": "What is the maximum time to respond to a Request for Evidence?", "expected_answer": "12 weeks (84 days); officers cannot grant additional time.", "expected_pages": [334], "answerable": true}
```

### Results

Answers by Claude Sonnet 5.5, graded by Claude Haiku 5.5 (LLM-as-judge). Full per-question report: [evals/results.md](evals/results.md).

| Metric | Before fixes, no rerank | Before fixes, rerank | **After fixes, no rerank** | After fixes, rerank |
|---|---|---|---|---|
| Retrieval hit rate@5 (right page in top 5) | 91% (31/34) | 94% (32/34) | **91% (31/34)** | 94% (32/34) |
| Answer correctness (34 answerable) | 91% (30/33)* | 88% (30/34) | **97% (33/34)** | 88% (30/34) |
| Correctly said "I don't know" (6 unanswerable) | 50% (3/6) | 50% (3/6) | **100% (6/6)** | 100% (6/6) |
| Wrongly declined an answerable question | 0/34 | 0/34 | **0/34** | 2/34 |
| **Overall correct (40)** | 85% (33/39)* | 83% (33/40) | **98% (39/40)** | 90% (36/40) |
| Answers with citations | 100% | 100% | **100%** | 100% |
| Median latency | 4.1 s | 7.1 s | **6.0 s** | 8.6 s |
| Avg cost per question | $0.0145 | $0.0139 | **$0.0149** | $0.0141 |

\* One "before" answer couldn't be graded, so it's out of 33.

**Free model comparison.** The same 40 questions on OpenAI's open-weight gpt-oss-120b, running on Groq's free tier:

| | **Claude Sonnet 5.5** (default) | **gpt-oss-120b on Groq** (free tier) |
|---|---|---|
| Overall correct (40) | **98% (39/40)** | 78% (31/40) |
| Answer correctness (34 answerable) | **97% (33/34)** | 74% (25/34) |
| Correctly said "I don't know" (6) | 100% (6/6) | 100% (6/6) |
| Retrieval hit rate@5 | 91% (31/34) | 88% (30/34) |
| Answers with citations | 100% | 100% |
| Median latency | 6.0 s | **3.0 s** |
| Cost per question | ~$0.015 | **$0** (free tier) |
| Limits | your spending cap | ~1 question/min, a few dozen/day |

Groq is twice as fast and free, and it declines just as reliably, but its answers more often leave out a condition the source states (74% vs 97% correct). For a Q&A tool about immigration rules, a missing condition is the costly kind of mistake, so Claude stays the default and Groq is an option for anyone who wants $0 answers. Details in [evals/results.md](evals/results.md#free-model-gpt-oss-120b-on-groq).

**What the evals caught.** The first run exposed two bugs, both fixed in the "after" columns:

1. **Query rewriting never ran.** Newer Claude models reject the `temperature` setting, the rewrite call failed, and DocuMind quietly fell back to searching the raw question. It now retries without `temperature` and remembers which models reject it.
2. **"I don't know" was under-counted.** Claude often declines and then lists related rules with citations, and the old check treated any cited answer as an answer. A decline now has to open with the exact "I don't know" sentence, and the UI shows the related rules under a "Not found in the documents" note.

**What the evals decided.** Cross-encoder reranking (FlashRank) was meant to sharpen the top 5, but here it made answers worse (90% vs 98% overall) and slower (+2.5 s). On a legal manual where neighbouring passages look alike, it sometimes swapped out the passage that states the rule. So reranking is **off by default** (a toggle in the UI and in the API).

### Run it yourself

With the stack up:

```cmd
docker compose exec api python evals/run_evals.py --provider anthropic --compare
```

`--compare` runs every question twice, without and with reranking. Results go to `evals/results.md` and `evals/results.jsonl`. Other flags: `--judge-provider`, `--limit 5` for a quick check, `--set evals/eval_set.jsonl` for the small set about the sample docs. A small local model like `llama3.2` is a weak judge, so use Claude or OpenAI for grades you publish.

| Metric | Meaning |
|---|---|
| Retrieval hit rate@5 | One of the 5 sources given to the model is within one page of a page that states the answer |
| Answer correctness | The judge says the answer states the expected key facts |
| Correctly said "I don't know" | It declined a question the manual can't answer |
| Answers with citations | Share of answers that cite at least one source |

## Your OPT dates

International students live by OPT deadlines, and a wrong date can cost someone their status. **OPT dates** (top bar) asks for a program end date, plus optionally the OPT start or EAD end date, a STEM extension and an H-1B cap petition year. It returns a timeline:

| Date | Rule | Manual page |
|---|---|---|
| Apply for OPT: 90 days before to 60 days after program end | `opt_window` | 479 |
| File within 30 days of the DSO's recommendation | `dso_30` | 479 |
| Latest OPT start date you can request: program end + 60 days | `start_60` | 471 |
| All OPT done within 14 months of finishing study | `within_14` | 471 |
| OPT ends (up to 12 months; estimated from the start date until you have an EAD) | `twelve_months` | 471 |
| Unemployment limit: 90 days, or 150 with STEM | `unemployment_*` | 471, 472 |
| Apply for STEM OPT: up to 90 days before the OPT EAD expires | `stem_window` | 479 |
| STEM OPT: 24 months from the day after OPT ends | `stem_start` | 476 |
| Grace period: 60 days after the last EAD | `grace_60` | 471 |
| Cap-gap: status and work authorization extended to October 1 | `cap_gap` | 480 |

**Dates by code, not by the model.** Language models are unreliable at date arithmetic, so `app/timeline.py` computes every date (month ends and leap years included) and the model isn't involved at all: it's free and instant. Each rule's quote was checked word for word against the manual's text on the cited page. Every row in the UI shows a countdown ("open now · 12 days left", "in 59 days") and opens to the quoted rule. `POST /timeline` returns the same thing as JSON.

## Self-check and the Auto route

**Self-check** (`app/verify.py`). After an answer is written, Claude Haiku reads it, split into numbered sentences, next to the same sources, and reports:

- **unsupported sentences:** a number, date, condition or rule the sources don't contain or contradict. The UI highlights them with a dotted underline and a warning.
- **missing conditions:** limits or exceptions the sources state that change the answer but the answer leaves out. This is the mistake the evals found open models making most.

A passing answer shows "✓ Checked against its sources." The check costs about 0.05¢ and 1–2 seconds, and streamed answers still stream: the result arrives when the answer finishes. Turn it on per request with `"verify": true`, in the UI's Settings, or for everyone with `VERIFY_ANSWERS=true`. When an answer uses a visitor's private upload, its text stays out of traces.

**Auto route** (`"provider": "auto"`, or "Auto" in Settings). The evals showed a free model (gpt-oss-120b on Groq) is twice as fast as Claude but leaves out conditions more often (74% vs 97% correct). Auto gets the best of both:

1. Answer with the free model.
2. Run the self-check.
3. If it passes, that's the answer. If it finds an unsupported sentence or a missing condition, or the free tier is busy, ask Claude instead (and check that answer too).

The response says which happened (`route.escalated`, `route.why`), and the UI shows it in one line, for example "The free model (Groq) was tried first; its answer missed a condition the sources state, so Claude answered."

**What the measurements showed** (40 USCIS questions, [evals/results.md](evals/results.md#self-check-and-the-auto-route)):

| | Result |
|---|---|
| Claude Sonnet + self-check | **98% correct** (39/40), 6/6 "I don't know", 100% of answers checked, ~1.6¢ and 8.5 s each |
| False alarms on correct Claude answers, first checker | 11 of 14 (79%): it called extra detail "missing" |
| False alarms after tuning the checker | **2 of 23 (9%)** in the tuning set; 4 of 40 (10%) on the full set |
| Wrong Groq answers the tuned checker caught | **5 of 6** |

Two bugs turned up along the way, both found by measuring rather than by reading code:

1. **The first checker was far too strict** and flagged most correct answers, which would have sent nearly every question to Claude and erased the savings. Spelling out what counts as "missing" (only what makes the answer to this question wrong) fixed it.
2. **Auto's query rewrite ran on the free model.** When Groq's free tier was busy, the rewrite quietly failed, and Claude then answered from a weaker search: 77% correct instead of 97%. Auto now rewrites with Claude Haiku (about 0.01¢), and a test makes sure a busy free tier can't switch the rewrite off again.

The full Auto run happened after Groq's *daily* free limit had been used up by earlier runs, so 34 of 40 questions went straight to Claude. That shows the fallback working, but not the savings, which need a fresh daily quota to measure.

## Evals in CI

Two GitHub Actions workflows (`.github/workflows/`):

- **Tests** runs the full test suite (real Postgres with pgvector, fake model responses) on every push and pull request. Free.
- **Evals** runs after a change to `app/`, `evals/` or `requirements.txt` lands on `main`, or on demand from the Actions tab. It starts the API against the live Neon database, asks the 10 questions in `evals/smoke_set.jsonl` (8 answerable, 2 not) with Claude, grades them with Claude Haiku, and **fails if fewer than 80% are right**. The report appears on the run's summary page. About 15–20¢ per run.

To turn on the Evals workflow, add three repository secrets on GitHub (**Settings → Secrets and variables → Actions → New repository secret**): `NEON_DATABASE_URL`, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. Without them the job skips itself with a note. Locally, the same check is:

```cmd
docker compose exec api python evals/run_evals.py --set evals/smoke_set.jsonl --provider anthropic --min-correct 0.8
```

## Web search fallback

Some questions are about things the manual doesn't contain, such as current processing times, fees or visa bulletin dates. When DocuMind says "Not found in the documents," it offers a **Search official websites** button:

- **Official sources only.** `POST /ask/web` calls Claude's [web search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool) with `allowed_domains` set to U.S. government sites (uscis.gov, state.gov, dhs.gov, ice.gov, cbp.gov, dol.gov, justice.gov, federalregister.gov, ecfr.gov, usa.gov; set `WEB_SEARCH_DOMAINS` to a JSON list such as `["uscis.gov", "state.gov"]` to change them). Forums and law-firm blogs never appear, and a question no official site answers ("Who won the Super Bowl?") still gets "I couldn't find this on official websites."
- **Kept apart from the manual.** Web answers come from a separate endpoint and appear in their own box, labelled "Not in the USCIS Policy Manual · From official websites," with numbered links to the exact pages and their dates. They're never mixed into answers from the manual, and the evals above measure the manual alone.
- **On request, not automatic.** The visitor decides when it's worth the extra time (5–10 s) and cost: about 2–4¢, which is up to 2 searches at $10 per 1,000 plus tokens. `WEB_SEARCH_PER_DAY` caps searches for everyone together (50 on Render), on top of the normal per-visitor limits.
- **Not for private uploads.** The button only appears for questions about the shared library, so nothing about a visitor's own file is sent to a web search.

## Private uploads

On a public site, the shared library (the USCIS manual) is read-only, and visitors can still ask about their own documents. With `UPLOADS_PRIVATE=true`:

- **Private by design.** The UI gives each browser session a random, unguessable id and sends it with every request. An upload is stored with that id as its owner, so listing, searching (vector and keyword), asking about and deleting a file only work for the session that uploaded it. Every other visitor's search excludes it in SQL, and asking about someone else's document id answers "not found."
- **Cheap and bounded.** At most 3 files per visitor, 5 MB and about 60 pages each. Size is checked *before* the file is embedded, so an oversized upload costs nothing. Embedding a 60-page PDF with OpenAI costs well under a tenth of a cent.
- **Temporary.** Files expire after 6 hours and a background task deletes them, chunks included. Refreshing the page starts a new session, so earlier uploads become unreachable straight away.
- **Kept out of traces.** When an answer uses a private upload, Langfuse records the question, timings and cost, but not the document's text or the answer.
- **Shared library protected.** Visitors can't delete or replace anything ingested from the command line, and the health endpoint counts only the shared library, so nobody can tell what others uploaded.

Tests cover the isolation: two visitors uploading files with the same name, one visitor trying to list, search, ask about or delete the other's file, the limits, expiry, and traces.

## Tracing (Langfuse)

With Langfuse keys set, every `/ask` becomes one trace, so you can open any question and see what happened:

```
ask                 the question, the answer, total cost and latency, "I don't know" or not
├── query-rewrite   Claude Haiku: the search queries it wrote, tokens, cost, time
├── retrieval       the pages and sections that were found, time
└── answer          Claude Sonnet: the full prompt with sources, the answer, tokens, cost, time
```

Failed model calls are marked as errors. Tracing is optional: without keys it's off, and if Langfuse is unreachable answers still work (the error is logged once).

**Set it up (free):**

1. Sign up at [langfuse.com](https://langfuse.com) and pick the **US** region (or EU), then create a project. The free Hobby plan covers 50k units a month; each question uses about 5, so roughly 10,000 questions.
2. In the project, go to **Settings → API Keys** and create a key pair.
3. Add them to `.env`, and on Render to the `documind-api` service's environment:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

4. `docker compose up -d --build`, ask a question, and open **Tracing** in Langfuse. Local runs are tagged `local` and Render runs `production` (`LANGFUSE_ENVIRONMENT`).

Traces contain visitors' questions and the answers, so treat the Langfuse project as private.

## Configuration

Everything is set in `.env`; see `.env.example` for the full list. The most important settings:

| Setting | Default | Notes |
|---|---|---|
| `DEFAULT_PROVIDER` | `ollama` | Used when a request doesn't name one |
| `EMBED_MODEL` / `EMBED_DIM` | `nomic-embed-text` / `768` | Must match each other. Changing them means re-ingesting with `--reset` |
| `RERANK_PROVIDER` | `flashrank` | `flashrank`, `cohere` or `none` |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | `600` / `0.12` | Chunk size and overlap |
| `TOP_K` | `5` | Sources given to the model |
| `NEIGHBOR_CHARS` | `600` | Context added before/after each source (`0` = off) |
| `QUERY_REWRITE` | `true` | Rewrite questions into the documents' terms before searching |
| `WHOLE_DOC_CHUNKS` | `20` | When asking about specific documents, ones up to this many passages are read whole |
| `OVERVIEW_CHUNKS` | `10` | Passages spread across a bigger document for "summarize this"-type questions |
| `ANSWER_MAX_TOKENS` | `1500` | Longest answer; the app says so when an answer is cut short |
| `DOCUMIND_API_KEY` | empty | When set, the API requires `Authorization: Bearer <key>` |
| `UPLOADS_ENABLED` | `true` | `false` turns uploading and deleting off entirely |
| `UPLOADS_PRIVATE` | `false` | `true` for a public site: each visitor's uploads are private to them (see "Private uploads") |
| `PRIVATE_UPLOAD_MAX_MB` / `PRIVATE_UPLOAD_MAX_CHUNKS` | `5` / `100` | Size limits for a private upload (100 passages ≈ 60 pages) |
| `PRIVATE_UPLOADS_PER_SESSION` / `PRIVATE_UPLOAD_TTL_HOURS` | `3` / `6` | Files a visitor can have at once, and when they're deleted |
| `RATE_LIMIT_*` | `0` (off) | See "Cost and rate limits" |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | empty (off) | See "Tracing (Langfuse)" |
| `VERIFY_ANSWERS` / `VERIFY_MODEL` | `false` / `claude-haiku-5-5` | Self-check every answer by default, and the model that checks |
| `AUTO_FIRST` / `AUTO_FALLBACK` | `groq` / `anthropic` | The Auto route: which model answers first, and which takes over when the check fails |
| `WEB_SEARCH` / `WEB_SEARCH_PER_DAY` | `true` / `0` | Web search fallback (needs Claude) and its daily cap for everyone (`0` = no extra cap) |
| `LANGFUSE_HOST` | `https://us.cloud.langfuse.com` | Your Langfuse region's URL |
| `MODEL_PRICES` | built in | USD per 1M tokens, `{"model": [input, output]}` |

## Design choices

- **Postgres for everything.** pgvector stores the vectors and Postgres full-text search does the keywords, so there's one database to run, back up and deploy instead of a separate vector store.
- **Reciprocal Rank Fusion** merges the two result lists using only positions, so a keyword score and a cosine similarity never need to be put on the same scale.
- **Keyword search is BM25-style.** Postgres' own ranking treats every word alike, so "visa" (in thousands of passages) would count as much as "H-1B" (in a few). Each word's match is weighted by its inverse document frequency, as in BM25, with frequencies cached from `ts_stat` and refreshed after each ingest. Any word may match (not all of them), and hyphenated terms like "H-1B" or "cap-subject" stay whole.
- **Questions are cleaned up before searching.** Shorthand is mapped to official spelling ("h1b" → "H-1B", "i765" → "I-765"), and with `QUERY_REWRITE=true` a small model (Claude Haiku, a fraction of a cent) adds 1–2 search queries in the documents' own terms. Vector and keyword search run for every query, all lists are fused with RRF, and the reranker scores against the original question. If the rewrite fails, search simply uses the original question.
- **Partial answers beat "I don't know".** When the documents only cover part of a question (they never mention an "offer letter", say), the model says what's missing and gives the closest rules with citations. "I don't know" is reserved for when nothing relevant is found, and an answer that cites a source is never counted as "I don't know" in evals.
- **Rerank 20 → 5.** Fusion is fast but rough. A cross-encoder reads the question and passage together, which is more accurate but too slow to run on everything.
- **A fixed "I don't know" sentence** makes declining easy to detect and measure in evals.
- **The prompt forbids outside knowledge** and requires a `[n]` after every factual sentence. Citations are mapped back to sources, and numbers that point nowhere are reported as `invalid_citations`.
- **Chunks follow the document's sections.** Headings like `Volume 2 - …`, `Part F - …`, `Chapter 5 - …`, `C. …` and `2. …` (or Markdown `#` headings) are tracked, chunks never cross a section, and each chunk stores its heading path. The path is embedded with the passage and included in keyword search. A passage that never says "F-1" still matches F-1 questions when its chapter is about F-1 students.
- **Clean before chunking.** Lines repeated on most pages (a browser's print header/footer, with changing page numbers) are removed, as are menu text and footnote markers like `[59]` that the model could mistake for citations. Hyphens at line breaks are only joined inside words, so `Form I-765` stays intact.
- **Neighboring context.** Each source comes with up to `NEIGHBOR_CHARS` (600) characters of the passage before and after it in the same section, so a rule that starts in one chunk and ends in the next isn't cut off. Overlap between chunks isn't shown twice.
- **The prompt asks for exact details:** numbers, deadlines, form numbers and conditions as the sources state them, with the key phrase quoted.
- **Re-ingest is idempotent:** a content hash skips unchanged files, and a changed file replaces its old chunks in one transaction.
- **The embedding model is recorded in the database,** and the app refuses to start if it changes, because vectors from different models can't be compared.

## What's next

- **Re-measure the Auto route's savings** on a fresh Groq daily quota (free model first, Claude only when the
  self-check fails).
- **A second document set** (for example 10-K filings or a framework's docs) with its own eval set, to show the
  pipeline isn't tuned to the USCIS manual only.
- **Evals for private uploads:** questions about a visitor's own file, including summaries of whole documents.
- **An MCP server** so Claude Desktop and other agents can search the manual and get cited passages as a tool.
- **Grow the eval set** with the kinds of questions it still gets wrong, each checked against the page that answers it.

## Deploy (Render + Neon)

The live version runs two free Render web services (API and UI) and a free Neon Postgres database. Ollama can't run there, so it uses **Claude for answers** and **OpenAI for embeddings**. `render.yaml` holds all the settings.

**1. Create the database.** Sign up at [neon.tech](https://neon.tech) and create a project. Copy its **connection string** (it starts with `postgresql://` and ends with `?sslmode=require...`) and treat it like a password.

**2. Copy your local database into Neon.** Your PC already has the whole manual embedded with OpenAI, so there's nothing to re-embed: this copies the passages and vectors straight across. With the stack running, open **PowerShell** in the `documind` folder and run this, pasting your Neon string between the double quotes:

```powershell
docker compose exec -e NEON_URL="<your Neon connection string>" db sh -c 'pg_dump -U postgres --no-owner --no-privileges documind | sed -e "/transaction_timeout/d" -e "/^COMMENT ON EXTENSION/d" | psql "$NEON_URL" -v ON_ERROR_STOP=1 -q'
```

It takes a minute or two (the `sed` part skips two lines Neon doesn't accept). Check it worked (the count should be 4792):

```powershell
docker compose exec -e NEON_URL="<your Neon connection string>" db sh -c 'psql "$NEON_URL" -c "select count(*) from chunks"'
```

Only what's in your local library is copied, so remove anything private (like a resume you uploaded to test) from the Library page first.

**3. Push to GitHub:**

```cmd
git add .
git commit -m "USCIS eval set, page-level retrieval scoring, eval results"
git push
```

**4. Deploy on Render.** Sign in at [render.com](https://render.com) with GitHub, then go to **New → Blueprint** and pick your `documind` repo. Render reads `render.yaml` and asks for three secrets: `DATABASE_URL` (the Neon string), `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. Click **Apply**. The first build takes several minutes.

**5. Open your live link.** It's the `documind-ui` service's URL on the Render dashboard. Ask a question to check it works, then put the link at the top of this README.

Free Render services go to sleep when nobody uses them, so the first visit after a quiet spell can take a while to load.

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
  app/tools.py           calculator + date tools and the hand-written tool loop
  app/costs.py           tokens -> dollars
  app/ratelimit.py       per-visitor and daily limits
  app/tracing.py         optional Langfuse traces of every question
  app/web.py             web search fallback on official sites (Claude's web search tool)
  app/verify.py          self-check: unsupported sentences and missing conditions
  app/timeline.py        OPT / STEM OPT / cap-gap dates, computed by code with quoted rules
  .github/workflows/     tests on every push; answer-quality evals on main
  app/config.py          settings from .env
  app/db.py              Postgres + pgvector schema and connection pool
  app/rag/ingest.py      load, clean, chunk, embed, store (also a CLI)
  app/rag/retrieve.py    vector + keyword search, fusion
  app/rag/rerank.py      FlashRank / Cohere rerankers
  app/rag/answer.py      grounded prompt, citation parsing, "I don't know" detection
  evals/uscis_eval_set.jsonl  40 USCIS questions with expected answers and pages
  evals/eval_set.jsonl   40 questions about the sample docs
  evals/run_evals.py     hit rate@5, LLM-as-judge correctness, IDK accuracy
  evals/smoke_set.jsonl  the 10-question check CI runs
  evals/results.md       the latest eval report
  ui/streamlit_app.py    answer + clickable sources, document upload
  data/sample/           sample documents (replace with yours)
  tests/                 end-to-end tests against real Postgres
  Dockerfile, docker-compose.yml, start.sh
  render.yaml            Render Blueprint: API + UI as free web services
```
