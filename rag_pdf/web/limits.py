"""In-memory sliding-window limits: failed logins and questions per user.

The app runs as one process (see the Dockerfile), so memory is the right place for
these counters; a restart resets them, which is acceptable for both uses.
"""

import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable


class SlidingWindow:
    """At most ``limit`` events per key within ``window`` seconds."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self._clock = limit, window, clock
        self._events: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        events = self._events[key]
        while events and events[0] <= now - self.window:
            events.popleft()
        if not events:
            del self._events[key]  # keep memory bounded by active keys
            return deque()
        return events

    def retry_after(self, keys: Iterable[str]) -> int:
        """Seconds until every key is under its limit again; 0 if it is now."""
        now = self._clock()
        wait = 0.0
        with self._lock:
            for key in keys:
                events = self._recent(key, now)
                if len(events) >= self.limit:
                    wait = max(wait, events[0] + self.window - now)
        return math.ceil(wait)

    def record(self, keys: Iterable[str]) -> None:
        now = self._clock()
        with self._lock:
            for key in keys:
                self._recent(key, now)
                self._events[key].append(now)

    def clear(self, keys: Iterable[str]) -> None:
        with self._lock:
            for key in keys:
                self._events.pop(key, None)

    def attempt(self, key: str) -> int:
        """Record an event if the key is under its limit. Returns 0 when allowed, else
        the seconds to wait (and records nothing)."""
        now = self._clock()
        with self._lock:
            events = self._recent(key, now)
            if len(events) >= self.limit:
                return math.ceil(events[0] + self.window - now)
            self._events[key].append(now)
            return 0
