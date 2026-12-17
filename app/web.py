"""Web search fallback: when the documents don't answer a question, search official websites.

Uses Claude's built-in web search tool, limited to official U.S. government sites, so an answer
comes from uscis.gov or state.gov rather than a forum. The answer is kept apart from document
answers: it has its own endpoint (/ask/web), its own numbered sources (web pages, with links),
and the UI shows it in a separate "From official websites" box, only when the person asks for it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.costs import with_cost
from app.llm import AnthropicLLM, ProviderError, Usage

logger = logging.getLogger("documind.web")

WEB_IDK = "I couldn't find this on official websites."

WEB_PROMPT = f"""You answer U.S. immigration questions using ONLY official government web pages found
with the web search tool. The question was not answered by the USCIS Policy Manual.

Rules:
- Search, then answer briefly (a few sentences or bullets) using only facts from the results.
- Don't use outside knowledge, even if you're confident. Every fact must come from a result.
- If something changes over time (processing times, fees, visa bulletin dates), say what the page
  shows and, if it gives one, its date.
- If the results don't answer the question, reply exactly: "{WEB_IDK}"
- Don't give legal advice or tell the person what they should do.
- Answer in the language of the question."""


@dataclass
class WebSource:
    number: int
    url: str
    title: str
    page_age: str | None = None


@dataclass
class WebAnswer:
    answer: str
    sources: list[WebSource]
    found: bool
    searches: int
    model: str
    usage: Usage
    queries: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _tool(settings: Settings) -> dict:
    return {"type": "web_search_20250305", "name": "web_search", "max_uses": settings.web_search_max_uses,
            "allowed_domains": settings.web_search_domains}


def parse_response(content: list[dict]) -> tuple[str, list[WebSource], list[str], list[str]]:
    """Turn Claude's blocks into (answer with [n] markers, numbered sources, queries, errors).
    Only the text after the last search counts: text before it is Claude saying it will search."""
    ages: dict[str, str | None] = {}
    queries: list[str] = []
    errors: list[str] = []
    last_result = -1
    for i, block in enumerate(content):
        kind = block.get("type")
        if kind == "server_tool_use" and block.get("name") == "web_search":
            queries.append(str((block.get("input") or {}).get("query", "")))
        elif kind == "web_search_tool_result":
            last_result = i
            results = block.get("content")
            if isinstance(results, dict):  # an error, still sent with HTTP 200
                errors.append(str(results.get("error_code", "unknown")))
            else:
                for r in results or []:
                    ages[r.get("url", "")] = r.get("page_age")

    numbers: dict[str, int] = {}
    sources: list[WebSource] = []
    parts: list[str] = []
    for block in content[last_result + 1:]:
        if block.get("type") != "text":
            continue
        text = block.get("text", "")
        marks = []
        for c in block.get("citations") or []:
            url = c.get("url")
            if not url:
                continue
            if url not in numbers:
                numbers[url] = len(numbers) + 1
                sources.append(WebSource(numbers[url], url, c.get("title") or url, ages.get(url)))
            if numbers[url] not in marks:
                marks.append(numbers[url])
        parts.append(text + "".join(f" [{n}]" for n in marks))
    return "".join(parts).strip(), sources, queries, errors


async def web_answer(llm: AnthropicLLM, question: str, settings: Settings) -> WebAnswer:
    llm.ensure_configured()
    model = settings.web_search_model or llm.default_model
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    payload = {"model": model, "max_tokens": settings.web_search_max_tokens, "system": WEB_PROMPT,
               "messages": messages, "tools": [_tool(settings)]}
    content: list[dict] = []
    tin = tout = searches = 0
    for _ in range(3):  # a long search turn can pause; send it back to let Claude finish
        data = await llm.send(payload)
        u = data.get("usage") or {}
        tin += u.get("input_tokens") or 0
        tout += u.get("output_tokens") or 0
        searches += (u.get("server_tool_use") or {}).get("web_search_requests") or 0
        content = content + data.get("content", [])
        if data.get("stop_reason") != "pause_turn":
            break
        messages.append({"role": "assistant", "content": data.get("content", [])})
    answer, sources, queries, errors = parse_response(content)
    if "too_many_requests" in errors and not sources:
        raise ProviderError("anthropic", "web search is busy right now", 429)
    usage = with_cost("anthropic", model, Usage(input_tokens=tin, output_tokens=tout), settings)
    if usage.cost_usd is not None:
        usage.cost_usd = round(usage.cost_usd + searches * settings.web_search_price, 6)
    found = bool(sources) and not answer.startswith(WEB_IDK.rstrip("."))
    if not found:
        answer, sources = WEB_IDK, []
    logger.info("web search: found=%s searches=%d sources=%d errors=%s cost_usd=%s",
                found, searches, len(sources), errors, usage.cost_usd)
    return WebAnswer(answer, sources, found, searches, model, usage, queries, errors)
