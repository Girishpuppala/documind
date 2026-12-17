"""Self-check: does the answer say only what its sources say, and does it leave out anything that matters?

A second, small model (Claude Haiku by default) reads the answer, split into numbered sentences,
next to the same sources the answer was written from. It reports
  - unsupported: sentences stating a fact the sources don't contain, or contradict, and
  - missing: conditions, limits or exceptions the sources state that change the answer but the
    answer leaves out (the mistake the evals found open models making most often).
The UI highlights unsupported sentences, and the "auto" route uses the result to decide whether a
free model's answer is good enough or the question should go to a stronger model.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from app.config import Settings
from app.costs import with_cost
from app.llm import LLM, ChatRequest, Message, Usage
from app.rag.answer import source_block
from app.rag.retrieve import Hit

VERIFY_PROMPT = """You check an answer against the numbered sources it was written from.

Sources:

{sources}

Question: {question}

Answer, split into numbered sentences:
{sentences}

1. Unsupported: decide for each sentence whether the sources support it. A sentence is unsupported only
   if it states a specific fact (a number, date, deadline, condition, form or rule) that the sources don't
   contain, or that contradicts them. Paraphrases and fair summaries of the sources are supported.
   Sentences that only introduce or connect other sentences are fine.
2. Missing: list something only if, without it, the answer to THIS question is wrong or misleading. For
   example: the answer states a rule but leaves out an exception or limit the sources attach to that same
   rule; it presents one of several required conditions as if it were the only one; or it says the
   sources don't cover the question when they do. Do NOT list background requirements the question
   didn't ask about, related rules on other topics, procedures, or detail that would only make a correct
   answer more complete. Most good answers have nothing missing.

Reply with JSON only: {{"unsupported": [sentence numbers], "missing": ["one short sentence each"]}}"""

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(*])")
_MARKERS = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")


def split_sentences(answer: str) -> list[str]:
    """The answer's sentences, as they appear in it (bullets and bold markers kept in the text, so
    the UI can find and highlight them), skipping headings and very short fragments."""
    out: list[str] = []
    for line in answer.splitlines():
        line = _BULLET.sub("", line).strip()
        if not line or line.startswith("#"):
            continue
        for s in _SPLIT.split(line):
            s = s.strip()
            if len(_MARKERS.sub("", s).strip(" *_.:")) >= 12:
                out.append(s)
    return out


@dataclass
class Verification:
    checked: bool
    ok: bool = True
    unsupported: list[str] = field(default_factory=list)  # sentence texts, exactly as in the answer
    missing: list[str] = field(default_factory=list)
    model: str | None = None
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    error: str | None = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["usage"] = self.usage.model_dump()
        return d


async def verify_answer(llm: LLM, question: str, hits: list[Hit], answer: str, settings: Settings) -> Verification:
    """Check `answer` against `hits`. Never raises: a failed check comes back with checked=False."""
    t0 = time.perf_counter()
    model = settings.verify_model or llm.default_model
    sentences = split_sentences(answer)
    if not hits:
        return Verification(checked=False, error="no sources to check against")
    if not sentences:
        sentences = [answer.strip()]
    prompt = VERIFY_PROMPT.format(
        sources="\n\n---\n\n".join(source_block(i, h) for i, h in enumerate(hits, start=1)),
        question=question, sentences="\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1)))
    try:
        resp = await llm.chat(ChatRequest(provider=llm.name, model=model, temperature=0, max_tokens=2048,  # room to think
                                          messages=[Message(role="user", content=prompt)]))
    except Exception as e:  # noqa: BLE001 - a failed check must not break the answer
        return Verification(checked=False, model=model, error=str(e)[:200],
                            latency_ms=round((time.perf_counter() - t0) * 1000))
    usage = with_cost(llm.name, resp.model, resp.usage, settings)
    m = re.search(r"\{.*\}", resp.content, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        numbers = [int(n) for n in data.get("unsupported", []) if str(n).isdigit()]
        missing = [str(x).strip() for x in data.get("missing", []) if str(x).strip()]
    except (ValueError, TypeError, AttributeError):
        return Verification(checked=False, model=resp.model, usage=usage, error="unreadable check result",
                            latency_ms=round((time.perf_counter() - t0) * 1000))
    unsupported = [sentences[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(sentences)]
    return Verification(checked=True, ok=not unsupported and not missing, unsupported=unsupported,
                        missing=missing[:5], model=resp.model, usage=usage,
                        latency_ms=round((time.perf_counter() - t0) * 1000))
