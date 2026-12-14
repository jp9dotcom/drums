"""Mouse injection behind a safety gate."""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import Protocol

from pynput.mouse import Button, Controller

log = logging.getLogger(__name__)


class MouseBackend(Protocol):
    """What an injection backend must provide (pynput now; SendInput/uinput possible later)."""

    def position(self) -> tuple[int, int]:
        """Current cursor position in pixels."""

    def move_to(self, x: int, y: int) -> None:
        """Move the cursor to an absolute pixel position."""

    def press(self) -> None:
        """Press the left button."""

    def release(self) -> None:
        """Release the left button."""

    def click(self, right: bool) -> None:
        """Press and release the left or right button."""

    def scroll(self, notches: float) -> None:
        """Turn the wheel; positive = up. Fractions of a notch are allowed."""


class PynputMouse:
    """Backend using pynput."""

    def __init__(self) -> None:
        self._controller = Controller()

    def position(self) -> tuple[int, int]:
        """Current cursor position in pixels."""
        return self._controller.position

    def move_to(self, x: int, y: int) -> None:
        """Move the cursor to an absolute pixel position."""
        self._controller.position = (x, y)

    def press(self) -> None:
        """Press the left button."""
        self._controller.press(Button.left)

    def release(self) -> None:
        """Release the left button."""
        self._controller.release(Button.left)

    def click(self, right: bool) -> None:
        """Press and release the left or right button."""
        self._controller.click(Button.right if right else Button.left)

    def scroll(self, notches: float) -> None:
        """Turn the wheel; positive = up."""
        self._controller.scroll(0, notches)


class SafeMouse:
    """The only route to the OS mouse. Starts disabled; ``kill`` is permanent.

    Disabling it in any way also releases a held button, so a drag can never get stuck.
    Every action returns whether it was allowed.
    """

    def __init__(self, backend: MouseBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._enabled = False
        self._killed = False
        self._held = False

    def set_enabled(self, enabled: bool) -> None:
        """Allow or block injection. Cannot re-enable after ``kill``."""
        with self._lock:
            self._enabled = enabled and not self._killed
            if not self._enabled:
                self._release_held()

    def kill(self) -> None:
        """Block injection for the rest of the process. Nothing is injected after this returns."""
        with self._lock:
            self._killed = True
            self._enabled = False
            self._release_held()

    def position(self) -> tuple[int, int]:
        """Current cursor position in pixels (reading is always allowed)."""
        return self._backend.position()

    def move_to(self, x: int, y: int) -> bool:
        """Move the cursor."""
        with self._lock:
            if self._enabled:
                self._backend.move_to(x, y)
            return self._enabled

    def press(self) -> bool:
        """Press and hold the left button."""
        with self._lock:
            if self._enabled and not self._held:
                self._held = True
                self._backend.press()
            return self._enabled

    def release(self) -> bool:
        """Release the left button if AirTouch is holding it."""
        with self._lock:
            self._release_held()
            return self._enabled

    def click(self, right: bool = False) -> bool:
        """Click once."""
        with self._lock:
            if self._enabled:
                self._backend.click(right)
            return self._enabled

    def scroll(self, notches: float) -> bool:
        """Turn the wheel; positive = up."""
        with self._lock:
            if self._enabled:
                self._backend.scroll(notches)
            return self._enabled

    def _release_held(self) -> None:
        if self._held:
            self._held = False
            self._backend.release()


def enable_dpi_awareness() -> None:
    """Make Windows report and accept real pixels, whatever the display scaling.

    Must run before any window is created, otherwise the cursor lands in the wrong place.
    """
    per_monitor_v2 = ctypes.c_void_p(-4)
    if not ctypes.windll.user32.SetProcessDpiAwarenessContext(per_monitor_v2):
        log.warning("Could not set DPI awareness; check that the cursor reaches all screen corners")


def primary_screen_size() -> tuple[int, int]:
    """Width and height of the primary monitor in pixels."""
    metrics = ctypes.windll.user32.GetSystemMetrics
    return metrics(0), metrics(1)
