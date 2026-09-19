"""Tests for detect.Detector's watcher path and fallback path.

Watcher-path tests inject a FakeWatcher (duck-typing watcher.Watcher's public
contract: latest/wait/healthy/stop) so nothing here ever spawns a real
subprocess. Fallback-path tests monkeypatch detect.active_meeting_apps, the
same seam the pre-E2 detector used.
"""

from __future__ import annotations

import time

import pytest

from unmumble import detect
from unmumble.settings import SETTINGS


class FakeWatcher:
    """A Watcher stand-in whose health/apps a test controls directly."""

    def __init__(self, healthy: bool = True) -> None:
        self._healthy = healthy
        self._apps: set[str] = set()
        self._at = 0.0
        self.stopped = False
        self.wait_calls: list[float] = []
        self.restarts: list[str] = []

    def set_apps(self, apps: set[str], at: float) -> None:
        self._apps = apps
        self._at = at

    def set_healthy(self, healthy: bool) -> None:
        self._healthy = healthy

    def latest(self):
        if not self._healthy:
            return None
        return (set(self._apps), self._at)

    def healthy(self) -> bool:
        return self._healthy

    def wait(self, timeout: float) -> None:
        self.wait_calls.append(timeout)

    def stop(self) -> None:
        self.stopped = True

    def restart(self, reason: str) -> None:
        self.restarts.append(reason)


def _detector(watcher: FakeWatcher | None, **kw) -> detect.Detector:
    # Reconcile is off by default: these tests script the watcher directly and
    # must never shell out to the real `audioprocs` when the clock jumps.
    kw.setdefault("reconcile_seconds", 0)
    return detect.Detector(watcher=watcher, **kw)


# -- reconcile: a healthy heartbeat is not proof the child still sees ---------


def test_reconcile_catches_a_silent_watcher_and_restarts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured: the child heartbeated all night through sleep, then said
    nothing while the browser held the mic for 16 minutes. A fresh one-shot read
    disagrees with it -> use the one-shot answer now, restart the child."""
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    w.set_apps(set(), 0.0)
    truth: list[set[str]] = [set()]
    d = _detector(w, reconcile_seconds=20, reconcile=lambda: truth[0])
    assert d.poll() is None  # t=0: both agree, nothing on the mic
    now[0] = 10.0
    truth[0] = {"com.google.Chrome"}  # the browser takes the mic; the child says nothing
    assert d.poll() is None  # next reconcile not due yet
    assert w.restarts == []
    now[0] = 20.0
    assert d.poll() is None  # reconcile fires: mismatch -> restart, debounce starts
    assert w.restarts == ["child says set(), one-shot says {'com.google.Chrome'}"]
    now[0] = 22.0
    assert d.poll() == "start"
    assert d.apps == {"com.google.Chrome"}


def test_reconcile_agreeing_reads_never_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    w.set_apps(set(), 0.0)
    d = _detector(w, reconcile_seconds=20, reconcile=lambda: set())
    for t in (0.0, 20.0, 40.0, 60.0):
        now[0] = t
        assert d.poll() is None
    assert w.restarts == []


def test_reconcile_failure_keeps_the_watcher_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    w.set_apps({"us.zoom.xos"}, 0.0)

    def boom() -> set[str]:
        raise detect.DetectError("helper missing")

    d = _detector(w, reconcile_seconds=20, reconcile=boom)
    now[0] = 20.0
    assert d.poll() is None
    now[0] = 21.5
    assert d.poll() == "start"
    assert w.restarts == []


def test_reconcile_uses_the_real_one_shot_read_by_default() -> None:
    d = detect.Detector(watcher=FakeWatcher())
    assert d.reconcile is detect.active_meeting_apps
    assert d.reconcile_seconds == SETTINGS.watch_reconcile_seconds


# -- watcher path: time-based debounce --------------------------------------


def test_watcher_blip_shorter_than_debounce_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None

    now[0] += 0.5
    w.set_apps(set(), now[0])  # blip ends before START_DEBOUNCE_SECONDS
    assert d.poll() is None
    assert d.in_meeting is False


def test_watcher_sustained_start_debounce_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [2000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None  # t=0 since active started

    now[0] += SETTINGS.start_debounce_seconds - 0.1
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None  # not sustained long enough yet

    now[0] += 0.2  # now past START_DEBOUNCE_SECONDS since first active reading
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() == "start"
    assert d.in_meeting is True
    assert d.apps == {"us.zoom.xos"}


def test_watcher_stop_after_30s_silence_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [3000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None  # starts the sustain timer
    now[0] += SETTINGS.start_debounce_seconds + 0.1
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() == "start"

    now[0] += 1  # go silent
    w.set_apps(set(), now[0])
    assert d.poll() is None
    assert d.in_meeting is True

    now[0] += SETTINGS.stop_after_seconds  # 30s of silence since it went quiet
    w.set_apps(set(), now[0])
    assert d.poll() == "stop"
    assert d.in_meeting is False


def test_watcher_25s_silence_does_not_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [4000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None  # starts the sustain timer
    now[0] += SETTINGS.start_debounce_seconds + 0.1
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() == "start"

    now[0] += 1
    w.set_apps(set(), now[0])
    d.poll()

    now[0] += 25  # 25s of silence, short of the 30s threshold
    w.set_apps(set(), now[0])
    assert d.poll() is None
    assert d.in_meeting is True


# -- health / fallback --------------------------------------------------


def test_unhealthy_watcher_falls_back_to_count_based_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    w = FakeWatcher(healthy=False)
    d = _detector(w)

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    assert d.poll() is None  # 1st positive poll, START_AFTER_POLLS is 2
    assert d.poll() == "start"  # 2nd positive poll
    assert d.in_meeting is True

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: set())
    for _ in range(SETTINGS.stop_after_polls - 1):
        assert d.poll() is None
    assert d.poll() == "stop"


def test_kill_switch_forces_pure_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    SETTINGS.watcher_enabled = False
    w = FakeWatcher(healthy=True)
    w.set_apps({"us.zoom.xos"}, 0.0)
    d = _detector(w)

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    d.poll()
    d.poll()
    assert d.in_meeting is True
    # The watcher path never ran even though it reports healthy+active.
    assert w.wait_calls == []


# -- wait() / stop() ------------------------------------------------------


def test_wait_delegates_to_healthy_watcher() -> None:
    w = FakeWatcher(healthy=True)
    d = _detector(w)
    d.wait(5.0)
    assert w.wait_calls
    assert w.wait_calls[0] <= 5.0


def test_wait_falls_back_to_sleep_when_unhealthy(monkeypatch: pytest.MonkeyPatch) -> None:
    w = FakeWatcher(healthy=False)
    d = _detector(w)
    slept = []
    monkeypatch.setattr(detect.time, "sleep", lambda s: slept.append(s))
    d.wait(0.05)
    assert slept == [0.05]
    assert w.wait_calls == []


def test_stop_stops_the_watcher() -> None:
    w = FakeWatcher()
    d = _detector(w)
    d.stop()
    assert w.stopped is True


def test_daemon_never_blocks_when_child_stops_writing() -> None:
    """A watcher whose reader gets no more data must still return within the
    caller's own timeout, never longer, and poll() must keep answering."""
    w = FakeWatcher(healthy=True)
    w.set_apps(set(), 0.0)
    d = _detector(w)

    start = time.monotonic()
    d.wait(0.2)
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert d.poll() is None  # still answers, no exception, no hang


# -- fallback path unchanged (regression) --------------------------------


def test_fallback_start_after_two_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    SETTINGS.watcher_enabled = False
    d = _detector(None)
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    assert d.poll() is None
    assert d.poll() == "start"


def test_fallback_stop_after_six_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    SETTINGS.watcher_enabled = False
    d = _detector(None)
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    d.poll()
    d.poll()
    assert d.in_meeting is True
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: set())
    for _ in range(SETTINGS.stop_after_polls - 1):
        assert d.poll() is None
    assert d.poll() == "stop"


def test_detect_error_returns_none_and_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    SETTINGS.watcher_enabled = False
    d = _detector(None)

    def boom():
        raise detect.DetectError("no binary")

    monkeypatch.setattr(detect, "active_meeting_apps", boom)
    assert d.poll() is None


# -- path transitions ---------------------------------------------------------


def test_watcher_dying_mid_meeting_keeps_the_meeting_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """audioprocs crashes while a meeting is running: in_meeting carries over
    to the poll path (no false stop, no second start), and the poll path's
    own silence counter decides the end."""
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher(healthy=True)
    d = _detector(w)
    w.set_apps({"us.zoom.xos"}, 0.0)
    assert d.poll() is None
    now[0] = SETTINGS.start_debounce_seconds + 0.1
    assert d.poll() == "start"
    assert d.in_meeting is True

    w.set_healthy(False)  # child died
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    for _ in range(3):
        assert d.poll() is None, "still in the meeting, nothing to announce"
    assert d.in_meeting is True

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: set())
    for _ in range(SETTINGS.stop_after_polls - 1):
        assert d.poll() is None
    assert d.poll() == "stop"


def test_wait_under_kill_switch_is_a_plain_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    SETTINGS.watcher_enabled = False
    w = FakeWatcher(healthy=True)
    d = _detector(w)
    slept: list[float] = []
    monkeypatch.setattr(detect.time, "sleep", lambda s: slept.append(s))
    d.wait(5.0)
    assert slept == [5.0]
    assert w.wait_calls == []


# -- suppress_until_released(): the manual-stop latch --------------------


def test_suppress_until_released_blocks_start_on_watcher_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mic is still held right after a manual stop — without the latch
    this would be indistinguishable from a brand new meeting starting."""
    now = [5000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)

    d.suppress_until_released({"us.zoom.xos"})

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None
    now[0] += SETTINGS.start_debounce_seconds + 0.1
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None, "still held from the stopped call — must not start again"


def test_suppress_until_released_blocks_start_on_fallback_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    SETTINGS.watcher_enabled = False
    d = _detector(None)

    d.suppress_until_released({"us.zoom.xos"})

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    for _ in range(SETTINGS.start_after_polls + 1):
        assert d.poll() is None, "still held from the stopped call — must not start again"


def test_suppress_clears_once_mic_is_released_then_starts_again_watcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The latch must not wedge the daemon: once the mic is actually let go
    (and the debounced "stop" fires, ignored since nothing is recording), a
    fresh grab starts a new recording normally."""
    now = [6000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    w = FakeWatcher()
    d = _detector(w)
    d.suppress_until_released({"us.zoom.xos"})

    # An empty mic lifts the latch outright. No "stop" is emitted any more:
    # nothing was recording, and a phantom stop event was pure noise.
    w.set_apps(set(), now[0])
    assert d.poll() is None
    assert d.in_meeting is False

    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() is None
    now[0] += SETTINGS.start_debounce_seconds + 0.1
    w.set_apps({"us.zoom.xos"}, now[0])
    assert d.poll() == "start", "the latch must clear, not wedge the daemon forever"


def test_suppress_clears_once_mic_is_released_then_starts_again_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    SETTINGS.watcher_enabled = False
    d = _detector(None)
    d.suppress_until_released({"us.zoom.xos"})

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: set())
    assert d.poll() is None  # empty mic lifts the latch, no phantom "stop"
    assert d.in_meeting is False
    assert d.in_meeting is False

    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"us.zoom.xos"})
    assert d.poll() is None
    assert d.poll() == "start", "the latch must clear, not wedge the daemon forever"


def test_suppression_clears_when_a_different_app_takes_the_mic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live regression. Someone pressed "stop and save" during a call in the
    browser, then opened a Slack huddle. The browser let go
    of the mic only AFTER Slack had already taken it, so the meeting-app set was
    never empty — and the latch, which only cleared on an empty set, stayed on.
    Slack held the microphone for over four minutes and nothing was recorded.

    A meeting app that was NOT part of the stopped call is a NEW meeting. It has
    to clear the latch, never be swallowed by it."""
    SETTINGS.watcher_enabled = False
    detector = detect.Detector(watcher=None)
    detector.apps = {"com.google.Chrome"}
    detector.suppress_until_released({"com.google.Chrome"})

    # The stopped call's own app still holds the mic — stay quiet.
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"com.google.Chrome"})
    for _ in range(4):
        assert detector.poll() is None

    # A second app appears while the first has not let go yet.
    both = {"com.google.Chrome", "com.tinyspeck.slackmacgap"}
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: both)
    results = [detector.poll() for _ in range(SETTINGS.start_after_polls)]
    assert "start" in results
    assert "com.tinyspeck.slackmacgap" in detector.apps


def test_suppression_still_holds_for_the_app_that_was_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point of the latch: after a manual stop the meeting app is still
    holding the mic, and that same call must never be recorded twice."""
    SETTINGS.watcher_enabled = False
    detector = detect.Detector(watcher=None)
    detector.apps = {"com.google.Chrome"}
    detector.suppress_until_released({"com.google.Chrome"})
    monkeypatch.setattr(detect, "active_meeting_apps", lambda: {"com.google.Chrome"})
    for _ in range(8):
        assert detector.poll() is None


# -- sleep: a wall-clock jump the monotonic clock did not see means the Mac slept


def test_sleep_restarts_the_watcher_child(monkeypatch: pytest.MonkeyPatch) -> None:
    mono = [0.0]
    wall = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: mono[0])
    monkeypatch.setattr(time, "time", lambda: wall[0])
    w = FakeWatcher()
    w.set_apps(set(), 0.0)
    d = _detector(w)
    d.poll()
    mono[0] += 5
    wall[0] += 5
    d.poll()
    assert w.restarts == []
    mono[0] += 5
    wall[0] += 5 + 3600  # an hour of sleep the monotonic clock slept through too
    d.poll()
    assert w.restarts == ["wall clock jumped 3600s past the monotonic clock — the Mac slept"]
    mono[0] += 5
    wall[0] += 5
    d.poll()
    assert len(w.restarts) == 1
