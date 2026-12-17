"""Optional Langfuse tracing.

Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and every /ask becomes one Langfuse trace:

    ask (question → answer)
    ├── query-rewrite   generation: model, tokens, cost, the search queries it wrote
    ├── retrieval       retriever: search mode, reranker, the pages and sections it found
    └── answer          generation: model, tokens, cost, the answer

Without the keys this module does nothing. Tracing never breaks a request: if Langfuse is
unreachable or the SDK misbehaves, the error is logged once and the answer is returned as usual.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import Settings

logger = logging.getLogger("documind.tracing")


class Observation:
    """A Langfuse span or generation, or a stand-in that ignores every call when tracing is off."""

    def __init__(self, obs: Any = None):
        self._obs = obs

    def child(self, name: str, as_type: str = "span", **fields: Any) -> "Observation":
        if self._obs is None:
            return Observation()
        try:
            return Observation(self._obs.start_observation(name=name, as_type=as_type, **_clean(fields)))
        except Exception as e:  # noqa: BLE001 - tracing must never break a request
            _warn(e)
            return Observation()

    def end(self, **fields: Any) -> None:
        if self._obs is None:
            return
        try:
            if fields:
                self._obs.update(**_clean(fields))
            self._obs.end()
        except Exception as e:  # noqa: BLE001
            _warn(e)
        self._obs = None  # ending twice is harmless

    def fail(self, message: str) -> None:
        self.end(level="ERROR", status_message=message[:500])


class Tracer:
    def __init__(self, settings: Settings):
        self.client: Any = None
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            return
        try:
            from langfuse import Langfuse

            self.client = Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
                                   base_url=settings.langfuse_host, environment=settings.langfuse_environment)
            logger.info("Langfuse tracing on: %s (%s)", settings.langfuse_host, settings.langfuse_environment)
        except Exception as e:  # noqa: BLE001 - a bad key or missing package shouldn't stop the API
            logger.warning("Langfuse tracing off: %s", e)
            self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def trace(self, name: str, **fields: Any) -> Observation:
        if self.client is None:
            return Observation()
        try:
            return Observation(self.client.start_observation(name=name, as_type="chain", **_clean(fields)))
        except Exception as e:  # noqa: BLE001
            _warn(e)
            return Observation()

    def shutdown(self) -> None:
        if self.client is not None:
            try:
                self.client.shutdown()  # sends anything still queued
            except Exception as e:  # noqa: BLE001
                _warn(e)


def usage_fields(usage: Any) -> dict:
    """Langfuse usage and cost fields from DocuMind's Usage (tokens and dollars), skipping unknowns."""
    out: dict = {}
    tokens = {k: v for k, v in (("input", usage.input_tokens), ("output", usage.output_tokens)) if v is not None}
    if tokens:
        out["usage_details"] = tokens
    if usage.cost_usd is not None:
        out["cost_details"] = {"total": usage.cost_usd}
    return out


def _clean(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


_warned = False


def _warn(e: Exception) -> None:
    global _warned
    if not _warned:  # one line in the logs, not one per request
        logger.warning("Langfuse tracing error (requests are unaffected): %s", e)
        _warned = True
