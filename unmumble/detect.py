"""Detect a call starting and stopping by watching who holds the microphone.

Core Audio publishes a list of every process using audio, including whether each
one is currently capturing input. Reading it costs **zero** privacy permissions,
so this can poll forever without a single prompt — which is what lets the
expensive, permission-carrying capture start only once there is something to
record.

The signal is "an allowlisted meeting app is using the microphone", debounced in
both directions.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .settings import SETTINGS
from .watcher import Watcher

_log = logging.getLogger(__name__)


class DetectError(RuntimeError):
    """The audioprocs helper is missing or unreadable."""


def audio_processes() -> list[dict]:
    """Every process currently moving audio, from the `audioprocs` helper."""
    if not SETTINGS.audioprocs.exists():
        raise DetectError(f"helper not found: {SETTINGS.audioprocs}")
    try:
        out = subprocess.run(
            [str(SETTINGS.audioprocs)], check=True, capture_output=True, text=True, timeout=10
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise DetectError(f"audioprocs failed: {e}") from e
    try:
        return json.loads(out.stdout or "[]")
    except json.JSONDecodeError as e:
        raise DetectError(f"audioprocs returned non-JSON: {out.stdout[:120]!r}") from e


def meeting_app_for(bundle_id: str) -> str | None:
    """The allowlisted meeting app a bundle id belongs to, or None.

    Chromium/Electron apps never hold the microphone on their main bundle id — a
    helper process does, under the parent id plus a suffix. So an exact
    allowlist hit wins first, then the **longest** allowlisted id this one sits
    under.

    The trailing dot is the guard: without it `com.microsoft.teams` would
    swallow `com.microsoft.teams2`. Longest-prefix (not first-match) keeps the
    answer deterministic, since the allowlist is a frozenset with arbitrary
    iteration order.

    Always returns the parent id, never the helper's, so several helper PIDs of
    one app collapse to one app.
    """
    if not bundle_id:  # some audio processes report an empty bundle id
        return None
    if bundle_id in SETTINGS.meeting_bundle_ids:
        return bundle_id
    parents = [a for a in SETTINGS.meeting_bundle_ids if bundle_id.startswith(a + ".")]
    return max(parents, key=len) if parents else None


def meeting_apps(processes: list[dict]) -> set[str]:
    """Meeting apps holding the mic in an already-read process list (pure)."""
    matched = (meeting_app_for(p.get("bundle_id") or "") for p in processes if p.get("using_input"))
    return {app for app in matched if app}


def active_meeting_apps() -> set[str]:
    """Allowlisted meeting apps currently capturing microphone input."""
    return meeting_apps(audio_processes())


def _build_watcher() -> Watcher | None:
    """A real Watcher, or None if the binary is missing / fails to spawn.

    Never raises: an unbuilt helper is exactly the "unhealthy watcher" case, so
    the caller falls back to the one-shot path.
    """
    if not SETTINGS.audioprocs.exists():
        return None
    try:
        return Watcher()
    except Exception as e:  # noqa: BLE001 - construction must never crash the caller
        _log.warning("watcher: failed to start: %s", e)
        return None


@dataclass
class Detector:
    """Debounced call-active state machine.

    Call `poll()` on every tick; it returns "start", "stop" or None.

    Two independent debounces coexist. When `watcher` is healthy, "start" and
    "stop" are time-based against the microphone-state stream from
    `audioprocs --watch`. When it is not (missing binary, dead child, stale
    heartbeat), `poll()` falls back to a count-based debounce against a fresh
    one-shot read.
    """

    in_meeting: bool = False
    watcher: Watcher | None = None
    # Cross-check cadence for the watcher path.
    reconcile_seconds: float = SETTINGS.watch_reconcile_seconds
    # The fresh read the watcher is checked against. Injected in tests so a
    # scripted fake watcher never shells out to the real binary.
    reconcile: Callable[[], set[str]] = field(default=None)  # type: ignore[assignment]
    _last_reconcile_at: float | None = field(default=None, repr=False)
    _reconcile_override: tuple[set[str], float] | None = field(default=None, repr=False)
    _last_tick: tuple[float, float] | None = field(default=None, repr=False)  # (monotonic, wall)
    _last_processes: list[dict] = field(default_factory=list, repr=False)
    _last_processes_at: float | None = field(default=None, repr=False)
    _positive: int = field(default=0, repr=False)
    _negative: int = field(default=0, repr=False)
    _watch_active_since: float | None = field(default=None, repr=False)
    _watch_inactive_since: float | None = field(default=None, repr=False)
    apps: set[str] = field(default_factory=set)
    # The meeting apps that were on the microphone when a manual stop latched
    # the detector. `None` means no latch is held.
    _suppressed_apps: set[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.reconcile is None:
            self.reconcile = active_meeting_apps
        if self.watcher is None and SETTINGS.watcher_enabled:
            self.watcher = _build_watcher()

    def poll(self) -> str | None:
        self._restart_after_sleep()
        if SETTINGS.watcher_enabled and self.watcher is not None:
            latest = self.watcher.latest()
            if latest is not None:
                return self._poll_watcher(self._reconciled(latest))
        return self._poll_fallback()

    def _restart_after_sleep(self) -> None:
        """The Mac slept if the wall clock moved further than the monotonic
        clock since the last tick (macOS's monotonic clock pauses in sleep). A
        watcher child that lived through sleep heartbeats happily while seeing
        nothing, so it is replaced on wake, ahead of the reconcile catching it."""
        now = (time.monotonic(), time.time())
        last, self._last_tick = self._last_tick, now
        if last is None:
            return
        gap = (now[1] - last[1]) - (now[0] - last[0])
        if gap < SETTINGS.sleep_gap_seconds:
            return
        restart = getattr(self.watcher, "restart", None)
        if restart is not None:
            restart(f"wall clock jumped {gap:.0f}s past the monotonic clock — the Mac slept")

    def _reconciled(self, latest: tuple[set[str], float]) -> tuple[set[str], float]:
        """Every `reconcile_seconds`, compare the child's word against a fresh
        one-shot read. Agreement: the child's reading stands. Disagreement: the
        one-shot read is the truth, the child is restarted, and the one-shot
        read keeps winning until the child produces a reading NEWER than that
        check (a restarted child snapshots immediately; a child that is still
        lying is outvoted). A failed one-shot read changes nothing — the child
        is still the better of the two signals we have."""
        active, read_at = latest
        override = self._reconcile_override
        if override is not None:
            if read_at > override[1]:
                self._reconcile_override = None
            else:
                latest = override
        if self.reconcile_seconds <= 0:
            return latest
        now = time.monotonic()
        if (
            self._last_reconcile_at is not None
            and (now - self._last_reconcile_at) < self.reconcile_seconds
        ):
            return latest
        self._last_reconcile_at = now
        try:
            truth = self.reconcile()
        except DetectError as e:
            _log.warning("watcher: reconcile read failed: %s — keeping the child's reading", e)
            return latest
        if truth == latest[0]:
            return latest
        reason = f"child says {active!r}, one-shot says {truth!r}"
        restart = getattr(self.watcher, "restart", None)
        if restart is not None:
            restart(reason)
        else:
            _log.warning("watcher: stale — %s", reason)
        self._reconcile_override = (set(truth), now)
        return self._reconcile_override

    def mic_processes(self) -> list[dict]:
        """Every current audio process. From the watcher child when it is
        healthy (free), else from a one-shot read this method makes itself, at
        most once per reconcile interval."""
        if SETTINGS.watcher_enabled and self.watcher is not None and self.watcher.healthy():
            fetch = getattr(self.watcher, "latest_processes", None)
            if fetch is not None:
                return fetch()
        now = time.monotonic()
        if self._last_processes_at is None or now - self._last_processes_at >= max(
            SETTINGS.watch_reconcile_seconds, 1
        ):
            self._last_processes_at = now
            try:
                self._last_processes = audio_processes()
            except DetectError as e:
                _log.warning("mic watch: read failed: %s", e)
        return list(self._last_processes)

    def suppress_until_released(self, apps: set[str] | None = None) -> None:
        """A manual "stop" just finished a recording, but the meeting app still
        holds the microphone — without this, the very next `poll()` would see
        that same active mic and emit "start" again, recording the same call
        twice.

        The latch remembers WHICH apps were on the mic, and lifts as soon as
        either is true: nothing is on the mic any more, or an app that was not
        part of the stopped call appears. The second condition is not an
        optimisation, it is the correctness case — see `_suppressed`.
        """
        # The caller's snapshot is authoritative; `self.apps` is the fallback.
        # An EMPTY snapshot would make every active app look new and lift the
        # latch at once, so it degrades to the strict form: hold until the mic
        # is free.
        self._suppressed_apps = set(apps if apps is not None else self.apps)
        self.in_meeting = False
        self.apps = set()
        self._positive = 0
        self._negative = 0
        self._watch_active_since = None
        self._watch_inactive_since = None

    def _suppressed(self, active: set[str]) -> bool:
        """Is the latch still holding against this reading?

        Clearing only on an empty set was a real regression: a call was stopped
        in a browser and a Slack huddle opened; the browser let go of the
        microphone only after Slack had already taken it, so the set was never
        empty. The latch held for over four minutes across a completely
        different call, which went unrecorded.

        A meeting app outside the stopped call's snapshot is a different call,
        so it lifts the latch. The same app still holding is the case the latch
        exists for, so it does not.
        """
        if self._suppressed_apps is None:
            return False
        if active and not (active - self._suppressed_apps):
            return True
        if active and not self._suppressed_apps:
            return True
        self._suppressed_apps = None
        return False

    def wait(self, timeout: float) -> None:
        """Sleep up to `timeout`, waking early on a microphone-state change or
        when a pending debounce decision comes due."""
        if SETTINGS.watcher_enabled and self.watcher is not None and self.watcher.healthy():
            deadline = self._next_debounce_deadline()
            if deadline is not None:
                timeout = min(timeout, max(0.0, deadline - time.monotonic()))
            self.watcher.wait(timeout)
        else:
            time.sleep(max(0.0, timeout))

    def stop(self) -> None:
        if self.watcher is not None:
            self.watcher.stop()

    # -- watcher path: time-based debounce ------------------------------

    def _next_debounce_deadline(self) -> float | None:
        if not self.in_meeting and self._watch_active_since is not None:
            return self._watch_active_since + SETTINGS.start_debounce_seconds
        if self.in_meeting and self._watch_inactive_since is not None:
            return self._watch_inactive_since + SETTINGS.stop_after_seconds
        return None

    def _poll_watcher(self, latest: tuple[set[str], float]) -> str | None:
        active, _read_at = latest
        if self._suppressed(active):
            return None
        now = time.monotonic()

        if active:
            if self._watch_active_since is None:
                self._watch_active_since = now
            self._watch_inactive_since = None
        else:
            if self._watch_inactive_since is None:
                self._watch_inactive_since = now
            self._watch_active_since = None

        if (
            not self.in_meeting
            and active
            and (now - self._watch_active_since) >= SETTINGS.start_debounce_seconds
        ):
            self.in_meeting = True
            self.apps = active
            self._watch_active_since = None
            return "start"

        if self.in_meeting:
            if active:
                self.apps |= active
            elif (
                self._watch_inactive_since is not None
                and (now - self._watch_inactive_since) >= SETTINGS.stop_after_seconds
            ):
                self.in_meeting = False
                self.apps = set()
                self._watch_inactive_since = None
                return "stop"
        return None

    # -- fallback path: count-based debounce --------------------------

    def _poll_fallback(self) -> str | None:
        try:
            active = active_meeting_apps()
        except DetectError as e:
            # A detector failure must not crash the caller; treat it as "no
            # signal" and let the next tick retry.
            _log.warning("detect failed: %s", e)
            return None

        if self._suppressed(active):
            return None

        if active:
            self._positive += 1
            self._negative = 0
        else:
            self._negative += 1
            self._positive = 0

        if not self.in_meeting and self._positive >= SETTINGS.start_after_polls:
            self.in_meeting = True
            self.apps = active
            return "start"
        if self.in_meeting and self._negative >= SETTINGS.stop_after_polls:
            self.in_meeting = False
            self.apps = set()
            return "stop"
        if self.in_meeting and active:
            self.apps |= active
        return None
