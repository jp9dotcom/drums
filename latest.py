"""A one-item mailbox used between pipeline stages."""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class Latest(Generic[T]):
    """Holds only the newest value, so a slow consumer skips stale items.

    Unlike a queue it never builds up a backlog, which would add latency.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._value: T | None = None
        self._version = 0

    def put(self, value: T) -> None:
        """Replace the current value and wake any waiting consumer."""
        with self._cond:
            self._value = value
            self._version += 1
            self._cond.notify_all()

    def get_newer(self, seen: int, timeout: float) -> tuple[int, T | None]:
        """Return ``(version, value)`` newer than ``seen``, or ``(seen, None)`` on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._version > seen, timeout):
                return seen, None
            return self._version, self._value
