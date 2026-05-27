"""Adaptive rate limiter for API calls."""

import asyncio
import time


class AdaptiveRateLimiter:
    """Token-bucket rate limiter with adaptive backoff.

    Starts with configured rate, automatically slows down on 429 errors.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._min_interval = 60.0 / requests_per_minute
        self._last_request = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        """Wait until it's safe to make the next request."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_request = time.monotonic()

    def report_429(self):
        """Called when a 429 is received. Doubles the interval."""
        self._min_interval = min(self._min_interval * 2, 30.0)

    def report_success(self):
        """Called on success. Slowly restores rate toward target."""
        target = 60.0 / self.rpm
        self._min_interval = max(self._min_interval * 0.95, target)
