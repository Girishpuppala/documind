"""Turn retrieved chunks into a grounded prompt, and map the model's [n] markers back to sources."""

import re

from app.llm import Message
from app.rag.retrieve import Hit

# The exact sentence the model must use when the documents don't answer the question.
# Keeping it fixed makes "I don't know" easy to detect in evals.
IDK_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.

Rules:
- After every factual sentence, cite the source(s) it came from, like [1] or [2][3].
- Be precise. Give numbers, durations, deadlines, dates, form numbers and fees exactly as the
  sources state them, with the conditions and exceptions that apply. Don't round or generalize.
- When the exact wording of a rule matters, quote the key phrase from the source.
- If sources differ or a rule has several cases, give each case separately.
- Text marked "…" before or after a source is surrounding context from the same section; you
  may use it, citing that source's number.
- Only cite source numbers that exist. Never invent facts or sources.
- If the sources only partly answer the question, or use different terms than the question
  (for example they never mention an "offer letter"), say what they don't cover in one short
  sentence, then give the closest relevant rules they do contain, with citations.
- If the sources don't answer the question itself, begin your reply with exactly "{IDK_ANSWER}"
  You may then add up to 3 short bullets of closely related rules they do contain, with citations.
  Never begin that way when you can answer the question, even partly.
- Don't use outside knowledge, even if you're confident.
- For broad questions ("what does this say?", "summarize it"), give a short overview of at most
  6 bullet points with the most important facts, then suggest 2 specific follow-up questions.
- Be concise and answer in the language of the question."""

_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_IDK_PATTERNS = re.compile(
    r"i don'?t know based on the provided documents|"
    r"(?:the )?(?:provided )?(?:sources|documents|context) (?:do(?:es)? not|don'?t) (?:contain|mention|say|include|provide)|"
    r"(?:couldn'?t|could not|can'?t|cannot) find (?:that|this|the answer|any information)",
    re.I,
)


def source_label(h: Hit) -> str:
    label = f"{h.title} ({h.source}{f', page {h.page}' if h.page else ''})"
    return f"{label}\nSection: {h.section}" if h.section else label


def source_block(i: int, h: Hit) -> str:
    parts = [f"[{i}] {source_label(h)}"]
    if h.context_before:
        parts.append(f"…{h.context_before}")
    parts.append(h.text)
    if h.context_after:
        parts.append(f"{h.context_after}…")
    return "\n".join(parts)


def build_messages(question: str, hits: list[Hit], note: str = "") -> list[Message]:
    blocks = [source_block(i, h) for i, h in enumerate(hits, start=1)]
    user = (f"{note}\n\n" if note else "") + "Sources:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user)]


_OSS_CITE = re.compile(r"【\s*(\d+(?:\s*[,;]\s*\d+)*)\s*(?:†[^】]*)?】")


def normalize_citations(answer: str) -> str:
    """Some models (e.g. OpenAI's gpt-oss) cite as 【2†L13-L16】 instead of [2]: turn those into [2]."""
    return _OSS_CITE.sub(lambda m: f"[{m.group(1)}]", answer)


def extract_citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    """(valid source numbers in order of first use, numbers that point to no source)."""
    valid: list[int] = []
    invalid: list[int] = []
    for group in _CITE.findall(answer):
        for num in re.split(r"\s*[,;]\s*", group):
            n = int(num)
            target = valid if 1 <= n <= n_sources else invalid
            if n not in target:
                target.append(n)
    return valid, invalid


def is_idk(answer: str, cited: int = 0) -> bool:
    """Did the model decline? It did if it opens with the "I don't know" sentence (any related
    rules after it are extra context), or if it cites nothing and says the documents don't cover it.
    An answer that cites sources without opening that way is a (partial) answer."""
    if answer.lstrip().lower().startswith(IDK_ANSWER.lower().rstrip(".")):
        return True
    return cited == 0 and bool(_IDK_PATTERNS.search(answer))


def idk_context(answer: str) -> str:
    """What a decline says after the "I don't know" sentence (related rules), or ""."""
    text = answer.lstrip()
    if not text.lower().startswith(IDK_ANSWER.lower().rstrip(".")):
        return ""
    return text[len(IDK_ANSWER.rstrip(".")):].lstrip(". \n")
