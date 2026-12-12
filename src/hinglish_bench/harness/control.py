"""Cooperative pause/cancel controls for long-running benchmark runs."""

from __future__ import annotations

import time
from threading import Event


class RunControl:
    """Pause or cancel at safe boundaries between provider and tool operations."""

    def __init__(self) -> None:
        self._resume_event = Event()
        self._resume_event.set()
        self._cancel_event = Event()

    @property
    def paused(self) -> bool:
        return not self._resume_event.is_set() and not self.cancelled

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def pause(self) -> None:
        if not self.cancelled:
            self._resume_event.clear()

    def resume(self) -> None:
        self._resume_event.set()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._resume_event.set()

    def checkpoint(self) -> bool:
        """Wait while paused; return False after cancellation."""
        while not self._resume_event.wait(timeout=0.1):
            if self.cancelled:
                return False
        return not self.cancelled

    def wait(self, seconds: float) -> bool:
        """Wait for a delay while remaining responsive to pause and cancellation."""
        remaining = max(0.0, seconds)
        while remaining > 0:
            if not self.checkpoint():
                return False
            started = time.monotonic()
            self._resume_event.wait(timeout=min(0.1, remaining))
            if self.cancelled:
                return False
            if self._resume_event.is_set():
                remaining -= time.monotonic() - started
        return self.checkpoint()
