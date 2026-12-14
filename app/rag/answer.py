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
- Only cite source numbers that exist. Never invent facts or sources.
- If the sources don't contain the answer, reply with exactly: {IDK_ANSWER}
- Don't use outside knowledge, even if you're confident.
- Be concise and answer in the language of the question."""

_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_IDK_PATTERNS = re.compile(
    r"i don'?t know based on the provided documents|"
    r"(?:the )?(?:provided )?(?:sources|documents|context) (?:do(?:es)? not|don'?t) (?:contain|mention|say|include|provide)|"
    r"(?:couldn'?t|could not|can'?t|cannot) find (?:that|this|the answer|any information)",
    re.I,
)


def source_label(h: Hit) -> str:
    return f"{h.title} ({h.source}{f', page {h.page}' if h.page else ''})"


def build_messages(question: str, hits: list[Hit]) -> list[Message]:
    blocks = [f"[{i}] {source_label(h)}\n{h.text}" for i, h in enumerate(hits, start=1)]
    user = "Sources:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user)]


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


def is_idk(answer: str) -> bool:
    """Did the model say the documents don't answer the question?"""
    return bool(_IDK_PATTERNS.search(answer))
