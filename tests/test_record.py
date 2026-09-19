"""Finding the right recorder process, merging two tracks, and not losing audio.

Every `pgrep`, `kill` and `ffmpeg` is faked; no test touches a real process or
a real audio file.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from unmumble import record
from unmumble.settings import SETTINGS


def test_stop_waits_for_a_just_launched_recorder(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """`open -n` is async, so a stop issued within a second of starting can
    reach `stop()` before the recorder exists. Giving up on the first empty
    pgrep would leave it writing to unlinked paths for hours."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    # empty, empty, then the recorder appears; empty again once it is SIGTERMed
    lookups = [[], [], [4242], []]
    killed: list[list[str]] = []

    monkeypatch.setattr(record, "_tap_pids", lambda r: lookups.pop(0) if lookups else [])
    monkeypatch.setattr(record.subprocess, "run", lambda cmd, **k: killed.append(cmd))
    monkeypatch.setattr(record.time, "sleep", lambda s: None)

    record.stop(recording)

    assert ["kill", "-TERM", "4242"] in killed


def test_stop_gives_up_on_a_recorder_that_never_appears(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """The retry is bounded — it must not stall the caller's poll loop."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    monkeypatch.setattr(record, "_tap_pids", lambda r: [])
    monkeypatch.setattr(record.subprocess, "run", lambda cmd, **k: None)
    monkeypatch.setattr(record.time, "sleep", lambda s: None)
    monkeypatch.setattr(record, "_TAP_APPEAR_SECONDS", 0.0)  # the bound itself is not under test

    started = time.monotonic()
    with caplog.at_level("WARNING"):
        record.stop(recording)

    assert time.monotonic() - started < 1.0  # bounded, never a blocking wait
    assert any("no running recorder" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("wall_clock", "mic_rate", "mic_duration", "system_duration"),
    [
        # AirPods: Bluetooth HFP mode dropped capture to 24 kHz while the system
        # tap's header still said 48000 — a 2x error, and the system WAV's
        # declared duration is exactly half wall clock.
        pytest.param(1630.890667, 24000, 1630.890667, 815.56, id="airpods-2x"),
        # A Slack huddle: microphone at 16 kHz, same 48000 header on the system
        # tap — a 3x error, proving the fix is not restricted to powers of two.
        pytest.param(248.064, 16000, 248.064, 82.76, id="huddle-3x"),
    ],
)
def test_merge_corrects_the_system_track_by_borrowing_the_mics_declared_rate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wall_clock: float,
    mic_rate: int,
    mic_duration: float,
    system_duration: float,
) -> None:
    """Both measured failures share one root cause, not a coincidental
    power-of-two ratio: the system-audio tap always writes 48000 into its WAV
    header regardless of the device's real rate, and microphone + system share
    one device clock — so the system track's true rate is always whatever the
    microphone declares. The merge must borrow that rate, 2x or 3x."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    recording.mic_path.write_bytes(b"0" * 2048)
    recording.system_path.write_bytes(b"0" * 2048)
    out_path = tmp_path / "merged.wav"

    durations = {recording.mic_path: mic_duration, recording.system_path: system_duration}

    def fake_probe_seconds(path: Path) -> float:
        if path == out_path:
            return wall_clock  # the corrected merge, once ffmpeg has "run"
        return durations[path]

    def fake_probe_sample_rate(path: Path) -> int | None:
        return mic_rate if path == recording.mic_path else 48000

    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **_k):
        captured_cmd.extend(cmd)
        out_path.write_bytes(b"0")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(record, "probe_seconds", fake_probe_seconds)
    monkeypatch.setattr(record, "probe_sample_rate", fake_probe_sample_rate)
    monkeypatch.setattr(record.subprocess, "run", fake_run)

    result_path, stereo = record.merge_to_stereo(recording, out_path, wall_clock_seconds=wall_clock)

    assert result_path == out_path
    assert stereo is True
    filter_arg = captured_cmd[captured_cmd.index("-filter_complex") + 1]
    assert f"asetrate={mic_rate}" in filter_arg  # system track borrows the mic's declared rate
    assert "[0:a]aformat" in filter_arg  # mic track left uncorrected


def test_merge_short_output_is_reported_not_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A merge that comes back short of wall clock is a recorder that stopped
    early. It must NOT raise: the version that did once refused 70 minutes of a
    126-minute call, and the resulting note said nothing could be reconstructed
    while the audio sat in quarantine."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    recording.mic_path.write_bytes(b"0" * 2048)
    recording.system_path.write_bytes(b"0" * 2048)
    out_path = tmp_path / "merged.wav"
    wall_clock = 1200.0

    def fake_probe_seconds(path: Path) -> float:
        if path == out_path:
            return 600.0  # half the call — truncated by `join`
        return wall_clock  # both input tracks agree with wall clock

    def fake_run(cmd: list[str], **_k):
        out_path.write_bytes(b"0")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(record, "probe_seconds", fake_probe_seconds)
    monkeypatch.setattr(record, "probe_sample_rate", lambda p: 48000)
    monkeypatch.setattr(record.subprocess, "run", fake_run)

    result_path, stereo = record.merge_to_stereo(recording, out_path, wall_clock_seconds=wall_clock)

    assert (result_path, stereo) == (out_path, True)
    assert record.merge_shortfall(out_path, wall_clock) == pytest.approx(0.5)
    assert record.merge_shortfall(out_path, None) == 0.0  # no wall clock: nothing to compare


def test_merge_pads_the_shorter_track_instead_of_truncating_to_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`join` cuts the output to the SHORTER input. Measured: the system track
    stopped at 4194 s while the microphone ran to 6698 s, and the merge threw
    away 42 minutes of one side. Both tracks are padded to the longer one."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    recording.mic_path.write_bytes(b"0" * 2048)
    recording.system_path.write_bytes(b"0" * 2048)
    out_path = tmp_path / "merged.wav"
    durations = {recording.mic_path: 6697.984, recording.system_path: 4193.802, out_path: 6697.984}
    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **_k):
        captured_cmd.extend(cmd)
        out_path.write_bytes(b"0")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(record, "probe_seconds", lambda p: durations[p])
    monkeypatch.setattr(record, "probe_sample_rate", lambda p: 48000)
    monkeypatch.setattr(record.subprocess, "run", fake_run)

    record.merge_to_stereo(recording, out_path, wall_clock_seconds=7544.0)

    filter_arg = captured_cmd[captured_cmd.index("-filter_complex") + 1]
    assert filter_arg.count("apad=whole_dur=6697.984") == 2  # both tracks padded to the longer
    assert "join=inputs=2" in filter_arg


def test_merge_one_sided_fallback_still_succeeds_without_a_wall_clock_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The mono, one-sided fallback is a deliberate degrade and must not be
    caught by the merged-duration guard."""
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    recording.mic_path.write_bytes(b"0" * 2048)  # only the mic has audio
    out_path = tmp_path / "merged.wav"

    def fake_run(cmd: list[str], **_k):
        out_path.write_bytes(b"0")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(record, "probe_seconds", lambda p: 30.0)  # would fail tolerance if checked
    monkeypatch.setattr(record.subprocess, "run", fake_run)

    result_path, stereo = record.merge_to_stereo(recording, out_path, wall_clock_seconds=1200.0)

    assert result_path == out_path
    assert stereo is False


def test_merge_refuses_when_both_tracks_are_empty(tmp_path: Path) -> None:
    recording = record.Recording(
        system_path=tmp_path / "sys.wav", mic_path=tmp_path / "mic.wav", started_at=datetime.now()
    )
    with pytest.raises(record.RecordError):
        record.merge_to_stereo(recording, tmp_path / "merged.wav")


# --- discard() honours keep_audio -------------------------------------------
#
# One recorder crashed 11 seconds into a 32-minute call and the audio it had was
# deleted as "below minimum" — the one forensic artefact of the crash.


def _two_tracks(tmp_path: Path) -> record.Recording:
    rec = record.Recording(
        system_path=tmp_path / "s.wav", mic_path=tmp_path / "m.wav", started_at=datetime.now()
    )
    rec.system_path.write_bytes(b"x")
    rec.mic_path.write_bytes(b"x")
    return rec


def test_discard_removes_both_tracks_by_default(tmp_path) -> None:
    SETTINGS.keep_audio = False
    SETTINGS.quarantine_dir = tmp_path / "deleted-audio"
    rec = _two_tracks(tmp_path)
    record.discard(rec)
    assert not rec.system_path.exists() and not rec.mic_path.exists()


def test_discard_keeps_both_tracks_under_keep_audio(tmp_path) -> None:
    SETTINGS.keep_audio = True
    rec = _two_tracks(tmp_path)
    record.discard(rec)
    assert rec.system_path.exists() and rec.mic_path.exists()


# --- is_alive(): the per-tick liveness check ---------------------------------


def test_is_alive_true_when_the_recorder_process_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(record, "_tap_pids", lambda r: [4242])
    assert record.is_alive(_two_tracks(tmp_path)) is True


def test_is_alive_false_once_the_recorder_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(record, "_tap_pids", lambda r: [])
    monkeypatch.setattr(record.time, "sleep", lambda s: None)
    monkeypatch.setattr(record, "_TAP_APPEAR_SECONDS", 0.0)
    assert record.is_alive(_two_tracks(tmp_path)) is False


def test_sweep_orphans_leaves_files_alone_under_keep_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A restart must not wipe audio that `keep_audio` (or a merge failure)
    deliberately left on disk for forensics."""
    SETTINGS.keep_audio = True
    SETTINGS.recordings_dir = tmp_path
    monkeypatch.setattr(record.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": ""})())
    kept = tmp_path / "old-system.wav"
    kept.write_bytes(b"x")
    record.sweep_orphans()
    assert kept.exists()


# --- a recorder that is alive but writing nothing ---------------------------
#
# `is_alive` only asks whether the recorder process exists. A recorder that has
# stopped writing passes that check, and nothing else looks at the file until
# teardown, so a silent recorder costs the whole call.


def _rec(tmp_path, started_at):
    return record.Recording(
        system_path=tmp_path / "s.wav",
        mic_path=tmp_path / "m.wav",
        started_at=started_at,
    )


def test_a_growing_file_is_never_stalled(tmp_path):
    now = datetime(2026, 1, 8, 11, 0, 0)
    rec = _rec(tmp_path, now)
    watch = record.StallWatch()
    for i in range(1, 8):
        rec.system_path.write_bytes(b"x" * (i * 100_000))
        assert watch.is_stalled(rec, now=now + timedelta(seconds=i * 60)) is False


def test_a_file_that_never_grows_is_stalled_once_past_the_grace(tmp_path):
    now = datetime(2026, 1, 8, 11, 0, 0)
    rec = _rec(tmp_path, now)
    rec.system_path.write_bytes(b"")
    watch = record.StallWatch()
    assert watch.is_stalled(rec, now=now) is False
    grace = SETTINGS.recorder_stall_seconds
    assert watch.is_stalled(rec, now=now + timedelta(seconds=grace - 1)) is False
    assert watch.is_stalled(rec, now=now + timedelta(seconds=grace + 1)) is True


def test_a_missing_file_counts_as_no_audio(tmp_path):
    """One recorder never created the file at all."""
    now = datetime(2026, 1, 8, 11, 0, 0)
    rec = _rec(tmp_path, now)
    watch = record.StallWatch()
    watch.is_stalled(rec, now=now)
    assert watch.is_stalled(rec, now=now + timedelta(seconds=SETTINGS.recorder_stall_seconds + 1))


def test_a_recorder_that_stops_growing_midway_is_caught(tmp_path):
    """Died 5 minutes in, not at the start. Same loss, must be caught too."""
    now = datetime(2026, 1, 8, 11, 0, 0)
    rec = _rec(tmp_path, now)
    watch = record.StallWatch()
    rec.system_path.write_bytes(b"x" * 5_000_000)
    assert watch.is_stalled(rec, now=now + timedelta(seconds=300)) is False
    later = now + timedelta(seconds=300 + SETTINGS.recorder_stall_seconds + 1)
    assert watch.is_stalled(rec, now=later) is True


def test_the_watch_resets_for_a_new_recording(tmp_path):
    """After a restart the replacement recorder starts with a clean slate."""
    now = datetime(2026, 1, 8, 11, 0, 0)
    watch = record.StallWatch()
    first = _rec(tmp_path, now)
    first.system_path.write_bytes(b"")
    watch.is_stalled(first, now=now)
    assert watch.is_stalled(first, now=now + timedelta(seconds=SETTINGS.recorder_stall_seconds + 1))
    second = record.Recording(
        system_path=tmp_path / "s2.wav", mic_path=tmp_path / "m2.wav", started_at=now
    )
    second.system_path.write_bytes(b"")
    assert watch.is_stalled(second, now=now + timedelta(seconds=1)) is False


# --- deleted audio is recoverable for a week --------------------------------
#
# Every guard that protects a live recording is a judgement call that can be
# wrong once, and `unlink` is the part with no second chance.


def test_retiring_a_file_moves_it_out_of_harms_way(tmp_path):
    quarantine = tmp_path / "deleted-audio"
    SETTINGS.quarantine_dir = quarantine
    doomed = tmp_path / "call.wav"
    doomed.write_bytes(b"real audio")

    record.retire(doomed)

    assert not doomed.exists()
    survivors = list(quarantine.glob("*.wav"))
    assert len(survivors) == 1
    assert survivors[0].read_bytes() == b"real audio"


def test_two_files_of_the_same_name_both_survive(tmp_path):
    """Two recordings can produce the same track name; neither may clobber the
    other inside the safety net."""
    quarantine = tmp_path / "deleted-audio"
    SETTINGS.quarantine_dir = quarantine
    for body in (b"first", b"second"):
        doomed = tmp_path / "system.wav"
        doomed.write_bytes(body)
        record.retire(doomed)

    bodies = {p.read_bytes() for p in quarantine.glob("*.wav")}
    assert bodies == {b"first", b"second"}


def test_quarantine_prunes_only_what_is_past_the_retention(tmp_path):
    quarantine = tmp_path / "deleted-audio"
    quarantine.mkdir()
    SETTINGS.quarantine_dir = quarantine
    old = quarantine / "ancient.wav"
    old.write_bytes(b"x")
    stale = time.time() - (SETTINGS.quarantine_retention_days + 1) * 86400
    os.utime(old, (stale, stale))
    recent = quarantine / "yesterday.wav"
    recent.write_bytes(b"y")

    doomed = tmp_path / "new.wav"
    doomed.write_bytes(b"z")
    record.retire(doomed)

    assert not old.exists()
    assert recent.exists()


def test_retire_never_raises_on_a_missing_file(tmp_path):
    SETTINGS.quarantine_dir = tmp_path / "deleted-audio"
    record.retire(tmp_path / "not-there.wav")  # must not raise


def test_discard_retires_rather_than_deletes(tmp_path):
    quarantine = tmp_path / "deleted-audio"
    SETTINGS.quarantine_dir = quarantine
    SETTINGS.keep_audio = False
    rec = record.Recording(
        system_path=tmp_path / "s.wav",
        mic_path=tmp_path / "m.wav",
        started_at=datetime(2026, 1, 8, 11, 0, 0),
    )
    rec.system_path.write_bytes(b"sys")
    rec.mic_path.write_bytes(b"mic")

    record.discard(rec)

    assert not rec.system_path.exists()
    assert {p.read_bytes() for p in quarantine.glob("*.wav")} == {b"sys", b"mic"}
