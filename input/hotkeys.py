"""Global hotkeys using the Windows ``RegisterHotKey`` API.

pynput's hotkeys match on typed characters, which Ctrl+Alt (= AltGr) changes on many
keyboard layouts. ``RegisterHotKey`` matches virtual keys and also reports conflicts
with other programs, which matters for the kill switch.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable, Mapping
from ctypes import wintypes

log = logging.getLogger(__name__)

_MODIFIERS = {"alt": 0x1, "ctrl": 0x2, "shift": 0x4, "win": 0x8}
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012


def parse_hotkey(text: str) -> tuple[int, int]:
    """Convert e.g. ``"ctrl+alt+q"`` to ``(modifier flags, virtual-key code)``."""
    *modifiers, key = text.lower().replace(" ", "").split("+")
    if not modifiers or any(m not in _MODIFIERS for m in modifiers):
        raise ValueError(f"Hotkey {text!r} needs modifiers from {sorted(_MODIFIERS)}")
    if len(key) != 1 or not key.isascii() or not key.isalnum():
        raise ValueError(f"Hotkey {text!r} must end in a letter or digit")
    flags = 0
    for modifier in modifiers:
        flags |= _MODIFIERS[modifier]
    return flags, ord(key.upper())


class HotkeyListener:
    """Runs callbacks on its own thread, so they work even if the pipeline is busy."""

    def __init__(self, bindings: Mapping[str, Callable[[], None]]) -> None:
        self._bindings = [(text, *parse_hotkey(text), cb) for text, cb in bindings.items()]
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread_id = 0
        self._ready = threading.Event()
        self._failed: list[str] = []

    def start(self) -> list[str]:
        """Register the hotkeys. Returns those already taken by another program."""
        self._thread.start()
        self._ready.wait()
        return self._failed

    def stop(self) -> None:
        """Unregister the hotkeys and end the thread."""
        ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        message = wintypes.MSG()
        # Creates this thread's message queue, so stop() can post to it.
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        for i, (text, flags, key, _) in enumerate(self._bindings):
            if not user32.RegisterHotKey(None, i, flags | _MOD_NOREPEAT, key):
                self._failed.append(text)
        self._ready.set()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == _WM_HOTKEY:
                try:
                    self._bindings[message.wParam][3]()
                except Exception:
                    log.exception("Hotkey callback failed")
        for i in range(len(self._bindings)):
            user32.UnregisterHotKey(None, i)
