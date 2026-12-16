"""Simple in-memory rate limiting: per visitor per minute and per day, plus a global daily cap.

Good enough for one server instance (like a Render free web service). If you run several
instances, each keeps its own counts; move this to Redis or Postgres at that point.
"""

import time
from collections import deque


class RateLimiter:
    def __init__(self, per_minute: int = 0, per_day: int = 0, global_per_day: int = 0):
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_per_day = global_per_day
        self._hits: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()
        self._last_sweep = time.monotonic()

    @property
    def enabled(self) -> bool:
        return bool(self.per_minute or self.per_day or self.global_per_day)

    @staticmethod
    def _wait(hits: deque[float], window: float, limit: int, now: float) -> float | None:
        """Seconds until a slot frees up in this window, or None if under the limit."""
        recent = [t for t in hits if now - t < window]
        if len(recent) < limit:
            return None
        return window - (now - recent[-limit])

    def hit(self, key: str) -> tuple[int, str] | None:
        """Record a request. Returns None if allowed, else (retry_after_seconds, reason)."""
        if not self.enabled:
            return None
        now = time.monotonic()
        self._sweep(now)
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= 86400:
            hits.popleft()
        while self._global and now - self._global[0] >= 86400:
            self._global.popleft()

        checks = [
            (self.global_per_day, self._global, 86400, "The service has reached its daily question limit."),
            (self.per_day, hits, 86400, "You've reached today's question limit."),
            (self.per_minute, hits, 60, "Too many questions in a minute."),
        ]
        for limit, h, window, reason in checks:
            if limit:
                wait = self._wait(h, window, limit, now)
                if wait is not None:
                    return max(1, int(wait) + 1), reason
        hits.append(now)
        self._global.append(now)
        return None

    def _sweep(self, now: float) -> None:
        """Forget visitors with no requests in the last day, so memory doesn't grow forever."""
        if now - self._last_sweep < 600:
            return
        self._last_sweep = now
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] >= 86400]:
            del self._hits[key]
