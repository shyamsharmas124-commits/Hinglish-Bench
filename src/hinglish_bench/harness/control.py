"""Cooperative pause/cancel controls for long-running benchmark runs."""

from __future__ import annotations

import time
from threading import Condition


class RunControl:
    """Pause or cancel at safe boundaries between provider and tool operations."""

    def __init__(self) -> None:
        self._cond = Condition()
        self._paused = False
        self._cancelled = False

    @property
    def paused(self) -> bool:
        with self._cond:
            return self._paused and not self._cancelled

    @property
    def cancelled(self) -> bool:
        with self._cond:
            return self._cancelled

    def pause(self) -> None:
        with self._cond:
            if not self._cancelled:
                self._paused = True
                self._cond.notify_all()

    def resume(self) -> None:
        with self._cond:
            self._paused = False
            self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            self._cancelled = True
            self._paused = False
            self._cond.notify_all()

    def checkpoint_timed(self) -> tuple[bool, float]:
        """Wait while paused; return `(should_continue, paused_seconds)`."""
        with self._cond:
            if self._cancelled:
                return False, 0.0
            if not self._paused:
                return True, 0.0
            pause_started = time.monotonic()
            self._cond.wait_for(lambda: not self._paused or self._cancelled)
            paused_seconds = max(0.0, time.monotonic() - pause_started)
            return not self._cancelled, paused_seconds

    def checkpoint(self) -> bool:
        """Wait while paused; return False after cancellation."""
        should_continue, _ = self.checkpoint_timed()
        return should_continue

    def wait_timed(self, seconds: float) -> tuple[bool, float]:
        """Wait `seconds` while responsive to pause/cancel; return `(ok, paused_seconds)`."""
        remaining = max(0.0, seconds)
        paused_seconds = 0.0
        while remaining > 0:
            ok, pause_dt = self.checkpoint_timed()
            paused_seconds += pause_dt
            if not ok:
                return False, paused_seconds
            started = time.monotonic()
            with self._cond:
                if self._cancelled:
                    return False, paused_seconds
                if self._paused:
                    continue
                self._cond.wait_for(
                    lambda: self._paused or self._cancelled,
                    timeout=remaining,
                )
                if self._cancelled:
                    return False, paused_seconds
                if not self._paused:
                    remaining -= time.monotonic() - started
        ok, pause_dt = self.checkpoint_timed()
        return ok, paused_seconds + pause_dt

    def wait(self, seconds: float) -> bool:
        """Wait for a delay while remaining responsive to pause and cancellation."""
        ok, _ = self.wait_timed(seconds)
        return ok
