"""Watcher against a fake subprocess — never the real binary.

`popen` and `clock` are injected so these tests never spawn `audioprocs` and
never depend on wall-clock timing.
"""

from __future__ import annotations

import queue

from unmumble import watcher
from unmumble.settings import SETTINGS


class FakeLines:
    """A blocking line iterator, like a pipe that has no more data yet."""

    def __init__(self) -> None:
        self._q: queue.Queue[str | None] = queue.Queue()

    def push(self, line: str) -> None:
        self._q.put(line)

    def close(self) -> None:
        self._q.put(None)

    def __iter__(self) -> FakeLines:
        return self

    def __next__(self) -> str:
        line = self._q.get()
        if line is None:
            raise StopIteration
        return line


class FakeProc:
    def __init__(self, exit_code: int | None = None) -> None:
        self.stdout = FakeLines()
        self._exit_code = exit_code
        self.terminated = False

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.stdout.close()

    def kill(self) -> None:
        self.terminated = True
        self.stdout.close()

    def wait(self, timeout: float | None = None) -> int:
        return self._exit_code or 0


class FakePopen:
    """Records every spawn and hands back scripted fake processes in order."""

    def __init__(self, procs: list[FakeProc]) -> None:
        self._procs = list(procs)
        self.calls = 0

    def __call__(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        if self._procs:
            return self._procs.pop(0)
        return FakeProc()


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_watcher(popen: FakePopen, clock: FakeClock) -> watcher.Watcher:
    return watcher.Watcher(binary_path="fake-audioprocs", popen=popen, clock=clock)


def test_healthy_child_reports_apps() -> None:
    proc = FakeProc()
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        proc.stdout.push('[{"bundle_id": "us.zoom.xos", "using_input": true}]')
        # drain: healthy() polls state set by the reader thread; give it a moment.
        import time as _t

        for _ in range(200):
            if w.latest() is not None:
                break
            _t.sleep(0.01)
        latest = w.latest()
        assert latest is not None
        apps, _at = latest
        assert apps == {"us.zoom.xos"}
        assert w.healthy() is True
    finally:
        w.stop()


def test_heartbeat_keeps_watcher_healthy_without_app_data() -> None:
    proc = FakeProc()
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        proc.stdout.push('{"heartbeat": 0}')
        import time as _t

        for _ in range(200):
            if w.healthy():
                break
            _t.sleep(0.01)
        assert w.healthy() is True
    finally:
        w.stop()


def test_stale_heartbeat_marks_unhealthy() -> None:
    proc = FakeProc()
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        clock.advance(SETTINGS.watch_heartbeat_timeout_seconds + 1)
        assert w.healthy() is False
        assert w.latest() is None
    finally:
        w.stop()


def test_dead_child_is_unhealthy_immediately() -> None:
    proc = FakeProc(exit_code=1)
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        assert w.healthy() is False
    finally:
        w.stop()


def test_old_binary_immediate_exit_is_unhealthy() -> None:
    # An old binary that doesn't understand --watch exits right away.
    proc = FakeProc(exit_code=0)
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        assert w.healthy() is False
    finally:
        w.stop()


def test_restart_attempted_at_most_once_per_backoff_window() -> None:
    dead1 = FakeProc(exit_code=1)
    dead2 = FakeProc(exit_code=1)
    clock = FakeClock()
    fake_popen = FakePopen([dead1, dead2])
    w = _make_watcher(fake_popen, clock)
    try:
        assert fake_popen.calls == 1
        # Still unhealthy, but inside the backoff window -> no second spawn yet.
        assert w.healthy() is False
        assert w.healthy() is False
        assert fake_popen.calls == 1

        clock.advance(SETTINGS.watch_restart_backoff_seconds + 1)
        assert w.healthy() is False
        assert fake_popen.calls == 2
    finally:
        w.stop()


def test_wait_returns_within_timeout_even_with_no_activity() -> None:
    proc = FakeProc()
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    try:
        import time as _t

        start = _t.monotonic()
        w.wait(0.2)
        elapsed = _t.monotonic() - start
        assert elapsed < 1.0
    finally:
        w.stop()


def test_stop_is_idempotent_and_marks_unhealthy() -> None:
    proc = FakeProc()
    clock = FakeClock()
    w = _make_watcher(FakePopen([proc]), clock)
    w.stop()
    w.stop()  # must not raise
    assert w.healthy() is False
    assert proc.terminated is True


def test_child_gets_a_held_open_stdin_pipe_not_the_daemons_stdin(tmp_path) -> None:
    """Under launchd the daemon's stdin is /dev/null; the watcher binary exits
    the moment its stdin reads as closed. Inheriting it killed the child on
    every start, so the spawn must hand it a pipe we keep open."""
    import subprocess

    from unmumble import watcher as watcher_module

    seen: dict = {}

    class _Proc:
        stdout = None
        stdin = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs)
        return _Proc()

    binary = tmp_path / "audioprocs"
    binary.write_bytes(b"")
    w = watcher_module.Watcher(binary_path=binary, popen=fake_popen)
    try:
        w._spawn()
        assert seen.get("stdin") is subprocess.PIPE
    finally:
        w.stop()


def _wait_for(cond, tries: int = 200) -> None:  # noqa: ANN001
    """The reader thread sets state; give it a moment, never a fixed sleep."""
    import time as _t

    for _ in range(tries):
        if cond():
            return
        _t.sleep(0.01)


def test_restart_replaces_the_child_at_once_ignoring_backoff() -> None:
    """A reconcile mismatch means the child is lying, not merely dead — the
    restart must not wait out WATCH_RESTART_BACKOFF_SECONDS."""
    first, second = FakeProc(), FakeProc()
    popen = FakePopen([first, second])
    clock = FakeClock()
    w = watcher.Watcher(binary_path="/x/audioprocs", popen=popen, clock=clock)
    first.stdout.push('[{"bundle_id": "", "pid": 1, "using_input": false, "using_output": true}]\n')
    _wait_for(lambda: w.latest() == (set(), 0.0))
    clock.advance(1.0)
    w.restart("child says set(), one-shot says {'us.zoom.xos'}")
    assert popen.calls == 2
    assert first.terminated
    assert w.latest() is None  # nothing from the new child yet
    second.stdout.push(
        '[{"bundle_id": "us.zoom.xos", "pid": 2, "using_input": true, "using_output": true}]\n'
    )
    _wait_for(lambda: w.latest() == ({"us.zoom.xos"}, 1.0))
    assert w.healthy()
