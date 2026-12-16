"""Make questions searchable: fix shorthand people type, and rewrite casual questions into the
documents' own terminology.

People type "h1b", "f1" or "i765"; the USCIS manual always writes "H-1B", "F-1" and "Form I-765".
Keyword search needs the official spelling, and embeddings work better with it too.
"""

import json
import logging
import re

from app.config import Settings
from app.llm import LLM, ChatRequest, Message, ProviderError, Usage

logger = logging.getLogger("documind.query")

# Visa classes: h1b, h 1b, h-1b -> H-1B; f1 -> F-1; l1a -> L-1A; o1 -> O-1; j1 -> J-1 ...
_VISA = re.compile(r"\b([hfjlmoe])\s?-?\s?(\d)([ab])?\b", re.I)
# Forms: i765, i-765, i 20 -> I-765, I-20
_FORM = re.compile(r"\bi\s?-?\s?(\d{2,3})([a-z])?\b", re.I)

# Acronyms spelled out, so passages that use the long form still match
_EXPAND = {
    "opt": "optional practical training",
    "cpt": "curricular practical training",
    "ead": "employment authorization document",
    "dso": "designated school official",
    "sevis": "Student and Exchange Visitor Information System",
    "sevp": "Student and Exchange Visitor Program",
    "rfe": "request for evidence",
    "gc": "green card permanent resident",
}


def normalize_query(question: str) -> str:
    q = _VISA.sub(lambda m: f"{m.group(1).upper()}-{m.group(2)}{(m.group(3) or '').upper()}", question)
    q = _FORM.sub(lambda m: f"I-{m.group(1)}{(m.group(2) or '').upper()}", q)
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", q)}
    extra = [long for short, long in _EXPAND.items() if short in words and long.lower() not in q.lower()]
    return f"{q} ({'; '.join(extra)})" if extra else q


# "Summarize this", "what does the uploaded document say?", "key points" ... Search can't answer
# these (no passage matches "summarize"), so they get a spread of the whole document instead.
_BROAD = re.compile(
    r"\b(summar\w*|overview|outline|tl;?dr|gist|main points|key points|highlights|"
    r"what('?s| is| are) (in|inside) (it|this|that|the|my)|"
    r"what (does|do|is|did)\b.{0,40}\b(doc|docs|document|documents|file|pdf|resume|it|this|that|these)\b"
    r".{0,25}\b(say|says|said|about|contain|contains|cover|covers|mention|mentions)\b|"
    r"\b(uploaded|attached) (doc|document|file|pdf)|"
    r"(describe|explain|review|read|analy[sz]e) (it|this|that|the|my)\b)", re.I)


def is_broad(question: str) -> bool:
    return bool(_BROAD.search(question))


REWRITE_PROMPT = """Turn the user's question into 1 or 2 short search queries for finding the answer
in official documents (for example the USCIS Policy Manual).

- Use the documents' own terms: "H-1B cap-subject petition", "post-completion OPT", "Form I-765",
  "designated school official (DSO)", "STEM OPT extension", "unemployment", "reporting requirements".
- Fix spelling and expand shorthand. Keep every specific detail from the question.
- If the question mentions something the documents may not use (like "offer letter"), add a
  query for the closest official concept (like "OPT employer reporting requirements").
- Don't answer the question.

Reply with JSON only: {{"queries": ["...", "..."]}}

Question: {question}"""


async def rewrite_queries(llm: LLM, question: str, settings: Settings) -> tuple[list[str], Usage, str]:
    """Ask a small, fast model for better search queries. Returns ([], empty usage, model)
    on any failure: search then simply runs on the original question."""
    model = settings.rewrite_models.get(llm.name) or llm.default_model
    req = ChatRequest(provider=llm.name, model=model, temperature=0, max_tokens=1024,
                      messages=[Message(role="user", content=REWRITE_PROMPT.format(question=question))])
    try:
        resp = await llm.chat(req)
    except ProviderError as e:
        logger.warning("query rewrite skipped: %s", e)
        return [], Usage(), model
    m = re.search(r"\{.*\}", resp.content, re.S)
    queries: list[str] = []
    if m:
        try:
            raw = json.loads(m.group(0)).get("queries", [])
            queries = [q.strip() for q in raw if isinstance(q, str) and q.strip()][:2]
        except ValueError:
            pass
    if not queries:
        logger.warning("query rewrite returned no usable queries: %r", resp.content[:200])
    return queries, resp.usage, resp.model
