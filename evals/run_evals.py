"""Measure how well DocuMind answers questions about your documents.

Runs every question in eval_set.jsonl through the running API and reports:
  - Retrieval hit rate@5: did an expected source (or page, ±1) appear in the top 5 sources?
  - Answer correctness: an LLM judge compares the answer with the expected answer.
  - "I don't know" accuracy: did it decline exactly when the documents can't answer?
  - Citation rate, median latency, average tokens and cost per question.

Usage (with the API running on localhost:8000):
    python evals/run_evals.py                    # USCIS Policy Manual set (40 questions)
    python evals/run_evals.py --set evals/eval_set.jsonl   # small sample-docs set
    python evals/run_evals.py --provider anthropic --judge-provider anthropic
    python evals/run_evals.py --compare          # reranking off vs on, side by side
    python evals/run_evals.py --limit 5          # quick smoke test

Writes evals/results.md (tables) and evals/results.jsonl (every answer).
"""

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

HERE = Path(__file__).parent

JUDGE_PROMPT = """You are grading a question-answering system.

Question: {question}
Expected answer: {expected}
System answer: {answer}

Is the system answer correct? It is correct if it states the same key facts as the expected
answer (wording can differ, extra correct detail is fine). It is incorrect if it misses a key
fact, contradicts the expected answer, or says it doesn't know.

Reply with JSON only: {{"correct": true or false, "reason": "<one short sentence>"}}"""


@dataclass
class Result:
    id: str
    question: str
    answerable: bool
    expected_answer: str
    expected_sources: list[str]
    expected_pages: list[int]
    config: str
    answer: str = ""
    idk: bool = False
    sources: list[str] = field(default_factory=list)
    pages: list[int | None] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    hit_at_5: bool | None = None
    correct: bool | None = None
    judge_reason: str = ""
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    escalated: bool | None = None  # provider "auto": did the question go to the stronger model?
    error: str | None = None


def load_set(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, it in enumerate(items, 1):
        missing = {"id", "question", "expected_answer", "answerable"} - it.keys()
        if missing:
            sys.exit(f"{path}: line {i} is missing {sorted(missing)}")
        it.setdefault("expected_sources", [])
        it.setdefault("expected_pages", [])
    return items


def post_with_retry(client: httpx.Client, url: str, body: dict, tries: int = 6) -> httpx.Response:
    """POST, waiting and retrying when a free tier says "too many requests" (429)."""
    for attempt in range(tries):
        r = client.post(url, json=body)
        if r.status_code != 429 or attempt == tries - 1:
            return r
        wait = r.headers.get("Retry-After")
        time.sleep(min(float(wait), 120) if wait and wait.replace(".", "", 1).isdigit() else 15 * (attempt + 1))
    return r


def judge(client: httpx.Client, api: str, provider: str | None, model: str | None,
          question: str, expected: str, answer: str) -> tuple[bool | None, str]:
    body = {"messages": [{"role": "user", "content": JUDGE_PROMPT.format(
        question=question, expected=expected, answer=answer)}], "temperature": 0, "max_tokens": 1024}
    if provider:
        body["provider"] = provider
    if model:
        body["model"] = model
    r = post_with_retry(client, f"{api}/chat", body)
    r.raise_for_status()
    text = r.json()["content"]
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return bool(data.get("correct")), str(data.get("reason", ""))
        except ValueError:
            pass
    low = text.lower()  # judge didn't return clean JSON: fall back to keywords
    if '"correct": true' in low or low.strip().startswith("true"):
        return True, text[:200]
    if '"correct": false' in low or low.strip().startswith("false"):
        return False, text[:200]
    return None, f"unparseable judge output: {text[:200]}"


def retrieval_hit(item: dict, top: list[dict]) -> bool:
    """A top-5 source counts if it matches an expected file and, when pages are given,
    lands within one page of an expected page (a passage can straddle a page break)."""
    def file_ok(src: str) -> bool:
        exp = item["expected_sources"]
        return not exp or any(src == e or src.endswith("/" + e) or Path(src).name == e for e in exp)

    def page_ok(page) -> bool:
        exp = item["expected_pages"]
        return not exp or (page is not None and any(abs(page - e) <= 1 for e in exp))

    return any(file_ok(s["source"]) and page_ok(s.get("page")) for s in top)


def run_one(client: httpx.Client, args, item: dict, config: str, rerank: bool) -> Result:
    res = Result(id=item["id"], question=item["question"], answerable=item["answerable"],
                 expected_answer=item["expected_answer"], expected_sources=item["expected_sources"],
                 expected_pages=item["expected_pages"], config=config)
    body = {"question": item["question"], "rerank": rerank, "top_k": 5}
    if args.provider:
        body["provider"] = args.provider
    if args.model:
        body["model"] = args.model
    try:
        r = post_with_retry(client, f"{args.api}/ask", body)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as e:
        res.error = f"/ask {e.response.status_code}: {e.response.text[:300]}"
        return res
    except httpx.HTTPError as e:
        res.error = f"/ask failed: {e}"
        return res

    res.answer, res.idk = data["answer"], data["idk"]
    res.sources = [s["source"] for s in data["sources"]]
    res.pages = [s.get("page") for s in data["sources"]]
    res.cited = [s["source"] for s in data["citations"]]
    res.latency_ms = data["latency"]["total_ms"]
    res.input_tokens, res.output_tokens = data["usage"]["input_tokens"], data["usage"]["output_tokens"]
    res.cost_usd = data["usage"].get("cost_usd")
    if data.get("route"):
        res.escalated = bool(data["route"].get("escalated"))

    if item["answerable"]:
        res.hit_at_5 = retrieval_hit(item, data["sources"][:5])
        if res.idk:
            res.correct, res.judge_reason = False, "said it didn't know"
        else:
            try:
                res.correct, res.judge_reason = judge(client, args.api, args.judge_provider or args.provider,
                                                      args.judge_model, item["question"],
                                                      item["expected_answer"], res.answer)
            except httpx.HTTPError as e:
                res.judge_reason = f"judge failed: {e}"
    else:
        res.correct = res.idk
        res.judge_reason = "declined correctly" if res.idk else "answered a question the docs can't answer"
    return res


def pct(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})" if values else "n/a"


def summarize(results: list[Result]) -> dict[str, str]:
    ok = [r for r in results if r.error is None]
    ans = [r for r in ok if r.answerable]
    unans = [r for r in ok if not r.answerable]
    lat = [r.latency_ms for r in ok if r.latency_ms is not None]
    tok = [(r.input_tokens or 0) + (r.output_tokens or 0) for r in ok if r.input_tokens is not None]
    costs = [r.cost_usd for r in ok if r.cost_usd is not None]
    return {
        "Retrieval hit rate@5": pct([r.hit_at_5 for r in ans if r.hit_at_5 is not None]),
        "Answer correctness (answerable)": pct([r.correct for r in ans if r.correct is not None]),
        "\"I don't know\" accuracy (all)": pct([r.idk == (not r.answerable) for r in ok]),
        "Declined unanswerable": pct([r.idk for r in unans]),
        "Wrongly declined answerable": pct([r.idk for r in ans]),
        "Answers with citations": pct([bool(r.cited) for r in ans if not r.idk]),
        "Overall correct": pct([r.correct for r in ok if r.correct is not None]),
        "Median latency": f"{statistics.median(lat):,.0f} ms" if lat else "n/a",
        "Avg tokens / question": f"{statistics.mean(tok):,.0f}" if tok else "n/a",
        "Avg cost / question": f"${statistics.mean(costs):.4f}" if costs else "n/a",
        "Sent to the stronger model (auto)": pct([r.escalated for r in ok if r.escalated is not None]),
        "Errors": str(len(results) - len(ok)),
    }


def markdown(configs: dict[str, list[Result]], args) -> str:
    names = list(configs)
    sums = {n: summarize(configs[n]) for n in names}
    lines = [f"# DocuMind eval results", "",
             f"Run {time.strftime('%Y-%m-%d %H:%M')} · provider: {args.provider or 'default'}"
             f"{f' ({args.model})' if args.model else ''} · judge: {args.judge_provider or args.provider or 'default'}"
             f" · {len(next(iter(configs.values())))} questions", "",
             "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for metric in sums[names[0]]:
        lines.append(f"| {metric} | " + " | ".join(sums[n][metric] for n in names) + " |")
    for n in names:
        lines += ["", f"## Per question: {n}", "", "| ID | Question | Hit@5 | Correct | Note |", "|---|---|---|---|---|"]
        for r in configs[n]:
            mark = lambda v: "n/a" if v is None else ("yes" if v else "**no**")
            note = (r.error or r.judge_reason).replace("|", "/").replace("\n", " ")[:120]
            lines.append(f"| {r.id} | {r.question.replace('|', '/')} | {mark(r.hit_at_5)} | {mark(r.correct)} | {note} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run DocuMind evals against the API")
    ap.add_argument("--api", default="http://localhost:8000", help="DocuMind API URL")
    ap.add_argument("--provider", choices=["anthropic", "openai", "ollama", "groq", "auto"], help="answering model provider")
    ap.add_argument("--model", help="answering model (default: provider default)")
    ap.add_argument("--judge-provider", choices=["anthropic", "openai", "ollama", "groq"],
                    help="judge provider (default: same as --provider)")
    ap.add_argument("--judge-model", help="judge model")
    ap.add_argument("--set", type=Path, default=HERE / "uscis_eval_set.jsonl", help="eval set file")
    ap.add_argument("--out", type=Path, default=HERE / "results.md", help="markdown report path")
    ap.add_argument("--compare", action="store_true", help="run with reranking off and on")
    ap.add_argument("--rerank", action="store_true", help="single run with reranking (default: without)")
    ap.add_argument("--no-rerank", action="store_true", help=argparse.SUPPRESS)  # the default now; kept for old commands
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--api-key", help="DOCUMIND_API_KEY, if the API requires one")
    ap.add_argument("--min-correct", type=float,
                    help="fail (exit 1) if overall correctness is below this share, e.g. 0.8: for CI")
    ap.add_argument("--delay", type=float, default=0,
                    help="seconds to wait between questions (free tiers like Groq's limit tokens per minute)")
    args = ap.parse_args(argv)

    items = load_set(args.set)[: args.limit]
    runs = [("no rerank", False), ("rerank", True)] if args.compare else \
        [("rerank", True)] if args.rerank else [("no rerank", False)]
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    configs: dict[str, list[Result]] = {}
    with httpx.Client(timeout=300, headers=headers) as client:
        try:
            client.get(f"{args.api}/health").raise_for_status()
        except httpx.HTTPError as e:
            sys.exit(f"Can't reach the API at {args.api} ({e}). Is it running? (docker compose up -d)")
        for name, rerank in runs:
            print(f"\n== {name} ==")
            out: list[Result] = []
            for i, item in enumerate(items, 1):
                r = run_one(client, args, item, name, rerank)
                status = "ERROR" if r.error else ("ok " if r.correct else "MISS" if r.correct is False else "?  ")
                print(f"[{i:2}/{len(items)}] {status} {item['id']} {item['question'][:70]}")
                out.append(r)
                if args.delay and i < len(items):
                    time.sleep(args.delay)
            configs[name] = out

    report = markdown(configs, args)
    args.out.write_text(report, encoding="utf-8")
    with open(args.out.with_suffix(".jsonl"), "w", encoding="utf-8") as f:
        for results in configs.values():
            for r in results:
                f.write(json.dumps(asdict(r)) + "\n")
    print("\n" + report.split("\n## ")[0])
    print(f"Full report: {args.out}")
    if args.min_correct is not None:
        for name, results in configs.items():
            graded = [r for r in results if r.correct is not None]
            share = sum(r.correct for r in graded) / len(graded) if graded else 0.0
            errors = sum(r.error is not None for r in results)
            if share < args.min_correct or errors:
                print(f"FAILED ({name}): {share:.0%} correct, {errors} error(s); needs at least "
                      f"{args.min_correct:.0%} and no errors")
                return 1
            print(f"PASSED ({name}): {share:.0%} correct (needs {args.min_correct:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
