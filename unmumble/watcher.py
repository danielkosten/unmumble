"""Owns the `audioprocs --watch` child process: spawn, read, restart, health.

`audioprocs --watch` is a long-running Core Audio listener that prints one
newline-delimited JSON line per microphone-state change, plus a
`{"heartbeat": ...}` line every few seconds so the parent can tell "nothing
changed" from "the child is dead". A background thread reads it so `Detector`
never blocks on a subprocess.

Health = a heartbeat within `SETTINGS.watch_heartbeat_timeout_seconds` AND the
child still alive. Unhealthy (dead child, stale heartbeat, or a binary too old
to understand `--watch`) means `latest()` returns `None` and the caller falls
back to the one-shot poll path. A restart is attempted at most once per
`SETTINGS.watch_restart_backoff_seconds`, and a state change logs exactly one
line, never one per tick.
"""

from __future__ import annotations

import contextlib
import json
import logging
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .settings import SETTINGS

_log = logging.getLogger(__name__)

PopenFn = Callable[..., subprocess.Popen]


class Watcher:
    """Spawns and supervises `audioprocs --watch`."""

    def __init__(
        self,
        binary_path: Path | str | None = None,
        heartbeat_seconds: int = 10,
        popen: PopenFn = subprocess.Popen,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._binary_path = binary_path or SETTINGS.audioprocs
        self._heartbeat_seconds = heartbeat_seconds
        self._popen = popen
        self._clock = clock

        self._cv = threading.Condition()
        self._proc: subprocess.Popen | None = None
        self._latest_apps: set[str] | None = None
        self._latest_processes: list[dict] = []
        self._latest_at: float | None = None
        self._last_heartbeat_at: float | None = None
        self._stopped = False
        self._last_restart_attempt: float | None = None
        self._reported_healthy: bool | None = None  # None = never reported yet

        self._spawn()

    # -- public contract ------------------------------------------------

    def latest(self) -> tuple[set[str], float] | None:
        """(meeting apps holding the mic, monotonic time of that reading), or
        None when the watcher is unhealthy — the caller then falls back."""
        if not self.healthy():
            return None
        with self._cv:
            if self._latest_apps is None or self._latest_at is None:
                return None
            return (set(self._latest_apps), self._latest_at)

    def latest_processes(self) -> list[dict]:
        """The child's last full process list (every microphone/speaker holder,
        not only allowlisted apps). Empty until the first snapshot; stale if the
        child is unhealthy, so callers pair it with `healthy()`."""
        with self._cv:
            return list(self._latest_processes)

    def wait(self, timeout: float) -> None:
        """Block until the next state change or `timeout`. Never longer."""
        with self._cv:
            self._cv.wait(timeout=max(0.0, timeout))

    def healthy(self) -> bool:
        """Child alive AND a heartbeat within the timeout. Also drives restart
        attempts and the one-line-per-state-change log — called at least once
        per Detector tick, so this is the only place that needs to check."""
        with self._cv:
            now = self._clock()
            alive = self._proc is not None and self._proc.poll() is None
            heartbeat_fresh = (
                self._last_heartbeat_at is not None
                and (now - self._last_heartbeat_at) < SETTINGS.watch_heartbeat_timeout_seconds
            )
            current = alive and heartbeat_fresh and not self._stopped
            self._report_health_locked(current)
            if not current and not self._stopped:
                self._maybe_restart_locked(now)
            return current

    def restart(self, reason: str) -> None:
        """Replace the child now, backoff ignored: the caller has evidence the
        child is lying (a one-shot read disagrees with it), which is a different
        fault from "dead" and must not wait out the restart window. `latest()`
        returns None until the new child's first snapshot line, which it writes
        immediately on start."""
        _log.warning("watcher: restarting — %s", reason)
        with self._cv:
            if self._stopped:
                return
            old = self._proc
            self._proc = None
            if old is not None:
                _reap(old)
            self._spawn_locked(self._clock())
            self._cv.notify_all()

    def stop(self) -> None:
        """Shut the child down. Idempotent, never raises."""
        with self._cv:
            self._stopped = True
            proc = self._proc
            self._proc = None
        if proc is not None:
            _reap(proc)
        with self._cv:
            self._cv.notify_all()

    # -- internals --------------------------------------------------------

    def _report_health_locked(self, current: bool) -> None:
        if self._reported_healthy is None:
            self._reported_healthy = current
            if not current:
                _log.warning("watcher: unhealthy at startup, using one-shot poll fallback")
            return
        if current == self._reported_healthy:
            return
        self._reported_healthy = current
        if current:
            _log.warning("watcher: recovered, resuming event-driven detection")
        else:
            _log.warning("watcher: unhealthy, falling back to one-shot poll")

    def _maybe_restart_locked(self, now: float) -> None:
        if (
            self._last_restart_attempt is not None
            and (now - self._last_restart_attempt) < SETTINGS.watch_restart_backoff_seconds
        ):
            return
        old = self._proc
        self._proc = None
        if old is not None:
            _reap(old)
        self._spawn_locked(now)

    def _spawn(self) -> None:
        with self._cv:
            self._spawn_locked(self._clock())

    def _spawn_locked(self, now: float) -> None:
        self._last_restart_attempt = now
        try:
            proc = self._popen(
                [str(self._binary_path), "--watch", "--heartbeat", str(self._heartbeat_seconds)],
                # stdin MUST be a pipe we hold open: the child exits when its
                # stdin closes (its "parent died" signal), and under a launch
                # daemon the parent's own stdin is /dev/null, which reads as
                # closed at once. Found live: healthy in a shell, "unhealthy,
                # falling back" every time under the daemon.
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as e:
            _log.warning("watcher: spawn failed: %s", e)
            self._proc = None
            return
        self._proc = proc
        self._last_heartbeat_at = now
        self._latest_apps = None
        self._latest_at = None
        thread = threading.Thread(target=self._read_loop, args=(proc,), daemon=True)
        thread.start()

    def _read_loop(self, proc: subprocess.Popen) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for raw_line in stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                with self._cv:
                    if self._proc is not proc:
                        return  # superseded by a restart; this reader is done
                    now = self._clock()
                    if isinstance(data, dict) and "heartbeat" in data:
                        self._last_heartbeat_at = now
                    elif isinstance(data, list):
                        from . import detect  # local: detect imports this module

                        self._latest_apps = detect.meeting_apps(data)
                        self._latest_processes = data
                        self._latest_at = now
                        self._last_heartbeat_at = now
                    self._cv.notify_all()
        except Exception as e:  # noqa: BLE001 - a reader crash must not crash the caller
            _log.warning("watcher: reader failed: %s", e)


def _reap(proc: subprocess.Popen) -> None:
    """Terminate and wait for a child so it never lingers as a zombie.

    The restart backoff spawns a fresh child every 30 s while the binary is
    broken; over weeks of uptime an unreaped child per attempt is a slow leak,
    so every retire goes through here. Bounded waits, never raises.
    """
    with contextlib.suppress(Exception):  # a dead/unreachable child is fine
        proc.terminate()
    try:
        proc.wait(timeout=2)
    except Exception:  # noqa: BLE001 - reaping must never raise
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=1)
    # Close our ends of the pipes on purpose. Refcounting would do it
    # eventually, but "eventually" in a 30 s restart loop over weeks of uptime
    # is a leak waiting for one traceback cycle to keep the object alive.
    for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
        with contextlib.suppress(Exception):
            if stream is not None:
                stream.close()
