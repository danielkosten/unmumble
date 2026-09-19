"""Start/stop the two-track recorder and merge the tracks into one stereo WAV.

Two tracks, never one: the microphone only ever hears you, and the system-audio
tap only ever hears everyone else. Keeping them apart is what makes "who said
what" free — the merged file puts you on the LEFT channel and the other
participants on the RIGHT, and `whisper-cli --diarize` then labels speakers by
channel with no ML model involved.

The recorder itself is AudioTap.app (https://github.com/danielkosten/audiotap),
launched through LaunchServices. That is not a style choice: macOS attributes
audio-capture permission to the responsible process, and a binary spawned
directly from a background daemon is handed digital silence instead of audio.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import rate_correction
from .settings import SETTINGS

_log = logging.getLogger(__name__)

_TAP_BINARY = "AudioTap.app/Contents/MacOS/audiotap"

# `open -n` is asynchronous: `start()` returns before LaunchServices has the
# recorder in the process table. A stop issued within a second of starting would
# then SIGTERM nothing, and the recorder would come up afterwards and write to
# already-unlinked paths for hours. So a miss is retried briefly before it is
# believed. This is a startup race, not a "wait for the app".
_TAP_APPEAR_SECONDS = 2.0
_TAP_APPEAR_INTERVAL = 0.25

# How long to wait for a SIGTERMed recorder to flush its WAV header before
# touching its file. Short: this only runs at startup.
_SWEEP_FLUSH_SECONDS = 5.0


class RecordError(RuntimeError):
    """Recorder could not be started, stopped, or merged."""


@dataclass
class Recording:
    system_path: Path
    mic_path: Path
    started_at: datetime
    # Bundle ids holding the microphone at the moment this recording started.
    # Carried forward across a restart or a rollover — same conversation, same
    # source apps.
    apps: frozenset[str] = field(default_factory=frozenset)

    @property
    def duration_seconds(self) -> float:
        return (datetime.now() - self.started_at).total_seconds()


def start() -> Recording:
    """Launch the recorder. Returns immediately; audio accrues in the background."""
    if not SETTINGS.audiotap_app.exists():
        raise RecordError(f"recorder not found: {SETTINGS.audiotap_app}")

    SETTINGS.recordings_dir.mkdir(parents=True, exist_ok=True)
    # The short random suffix is load-bearing, not decoration: two recordings
    # started in the same second would otherwise share a filename — they would
    # write over each other, and `stop()` (which finds the recorder by its
    # output path) could not tell the two processes apart.
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    token = uuid.uuid4().hex[:6]
    system_path = SETTINGS.recordings_dir / f"{stamp}-{token}-system.wav"
    mic_path = SETTINGS.recordings_dir / f"{stamp}-{token}-mic.wav"

    # The seconds cap is a belt-and-braces stop: if the parent process dies
    # without sending SIGTERM, the recorder still exits on its own instead of
    # filling the disk.
    subprocess.run(
        [
            "open",
            # -n forces a NEW instance. Without it LaunchServices just activates
            # the already-running recorder and silently ignores these arguments,
            # so a rollover (or a leftover recorder from a crashed parent) would
            # produce no recording at all — no error, just no audio.
            "-n",
            "-a",
            str(SETTINGS.audiotap_app),
            "--args",
            str(system_path),
            str(mic_path),
            str(SETTINGS.max_recording_seconds),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    _log.info("recording -> %s", system_path.name)
    return Recording(system_path=system_path, mic_path=mic_path, started_at=datetime.now())


def _tap_pids(recording: Recording) -> list[int]:
    """PIDs of the recorder for THIS recording only.

    Matching on the output path, not on the binary path: a rollover starts the
    next recording before the previous one is transcribed, so for a moment two
    recorders are alive. Matching the binary would SIGTERM both and silently
    truncate the conversation that is still in progress.
    """
    out = subprocess.run(
        ["pgrep", "-f", str(recording.system_path)], capture_output=True, text=True
    )
    return [int(line) for line in out.stdout.split() if line.strip().isdigit()]


def _tap_pids_settled(recording: Recording) -> list[int]:
    """`_tap_pids`, retried briefly so a just-launched recorder is not missed.

    Costs nothing in the normal case (the first lookup hits); only a genuine
    miss pays the full `_TAP_APPEAR_SECONDS`.
    """
    deadline = time.monotonic() + _TAP_APPEAR_SECONDS
    while True:
        pids = _tap_pids(recording)
        if pids or time.monotonic() >= deadline:
            return pids
        time.sleep(_TAP_APPEAR_INTERVAL)


def stop(recording: Recording, *, timeout: float = 10.0) -> Recording:
    """SIGTERM this recording's recorder and wait for it to flush both WAVs."""
    pids = _tap_pids_settled(recording)
    if not pids:
        _log.warning("no running recorder found for %s", recording.system_path.name)
    for pid in pids:
        subprocess.run(["kill", "-TERM", str(pid)], capture_output=True)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _tap_pids(recording):
        time.sleep(0.25)
    if _tap_pids(recording):
        _log.warning("recorder did not exit within %.0fs", timeout)
    return recording


def _live_recorders() -> dict[int, list[str]]:
    """pid -> argv of every recorder process alive right now."""
    out = subprocess.run(["pgrep", "-f", _TAP_BINARY], capture_output=True, text=True)
    pids = [int(line) for line in out.stdout.split() if line.strip().isdigit()]
    found: dict[int, list[str]] = {}
    for pid in pids:
        args = subprocess.run(["ps", "-o", "args=", "-p", str(pid)], capture_output=True, text=True)
        found[pid] = args.stdout.split()
    return found


def adopt_live() -> Recording | None:
    """A recorder still writing audio at startup is a call in progress, not an
    orphan: take it over rather than killing it.

    Every restart — a crash, a deploy, a manual reload — used to SIGTERM it, and
    the rest of the conversation went unrecorded. Only a recorder whose system
    track was written inside `SETTINGS.sweep_min_age_seconds` qualifies. One
    recording at a time: the first live one wins, any other is swept as before.
    """
    for _pid, argv in sorted(_live_recorders().items()):
        wavs = [Path(a) for a in argv if a.endswith(".wav")]
        if len(wavs) < 2:
            continue
        system_path, mic_path = wavs[0], wavs[1]
        if not system_path.exists() or not _recently_written(system_path):
            continue
        try:
            started_at = datetime.strptime(system_path.name[:17], "%Y-%m-%d_%H%M%S")
        except ValueError:
            started_at = datetime.fromtimestamp(system_path.stat().st_ctime)
        _log.warning(
            "adopting live recorder for %s (started %s) — a recording is in progress",
            system_path.name,
            started_at.strftime("%H:%M:%S"),
        )
        return Recording(system_path=system_path, mic_path=mic_path, started_at=started_at)
    return None


def sweep_orphans(keep: Recording | None = None) -> int:
    """Kill recorders left behind by a previous run and quarantine their audio.

    `keep` (from `adopt_live`) is the one recorder and pair of files this sweep
    must not touch. Any recorder alive at startup is by definition orphaned —
    nothing else starts them. Observed for real: two orphans ran 66 minutes and
    reached 2.2 GB. Returns the number of processes killed.
    """
    kept_paths = {str(keep.system_path), str(keep.mic_path)} if keep is not None else set()
    pids = [
        pid
        for pid, argv in _live_recorders().items()
        if not kept_paths or not (set(argv) & kept_paths)
    ]
    for pid in pids:
        subprocess.run(["kill", "-TERM", str(pid)], capture_output=True)
    if pids:
        _log.warning("killed %d orphaned recorder(s) from a previous run", len(pids))
        # AudioTap only patches the WAV header (which carries the length) on a
        # clean exit. Deleting — or probing — the file in the same breath as the
        # SIGTERM reads a header that still says zero, which is exactly how
        # 1.9 GB of real audio once got reported as "0s of audio".
        deadline = time.monotonic() + _SWEEP_FLUSH_SECONDS
        while time.monotonic() < deadline:
            if not set(_live_recorders()) & set(pids):
                break
            time.sleep(0.25)

    removed = 0
    if SETTINGS.recordings_dir.exists() and not SETTINGS.keep_audio:
        for leftover in SETTINGS.recordings_dir.glob("*.wav"):
            if str(leftover) in kept_paths:
                continue
            # A file touched seconds ago belongs to a recorder that is STILL
            # WRITING, which means a call is in progress and this sweep is about
            # to destroy it. "Orphan" is a claim about age; make it one.
            if _recently_written(leftover):
                _log.warning(
                    "not sweeping %s — written %.0fs ago, a recording is in progress",
                    leftover.name,
                    time.time() - leftover.stat().st_mtime,
                )
                continue
            retire(leftover)
            removed += 1
    if removed:
        _log.warning("retired %d orphaned recording file(s) to quarantine", removed)
    return len(pids)


def retire(path: Path) -> None:
    """Move `path` into the quarantine folder instead of deleting it.

    The one place audio leaves the recordings folder. Nothing here decides
    WHETHER a file should go — callers already made that call — only that the
    call stays reversible for `SETTINGS.quarantine_retention_days`. Every guard
    that protects a live recording is a judgement call that can be wrong once,
    and `unlink` is the part with no second chance.

    Never raises: a failure to retire must not abort a sweep or a teardown, and
    leaving the file in place is the safe outcome anyway.
    """
    try:
        if not path.exists():
            return
        SETTINGS.quarantine_dir.mkdir(parents=True, exist_ok=True)
        _prune_quarantine()
        # Two recordings produce the same track names, so a plain move would let
        # the second silently overwrite the first inside the safety net.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path.rename(SETTINGS.quarantine_dir / f"{path.stem}-{stamp}{path.suffix}")
        _log.info("retired %s to %s", path.name, SETTINGS.quarantine_dir)
    except OSError as e:
        _log.warning("could not retire %s: %s", path.name, e)


def _prune_quarantine() -> None:
    """Drop quarantined audio past the retention window. Never raises."""
    cutoff = time.time() - SETTINGS.quarantine_retention_days * 86400
    try:
        entries = list(SETTINGS.quarantine_dir.glob("*.wav"))
    except OSError:
        return
    for old in entries:
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            continue


def _recently_written(path: Path) -> bool:
    """Was this file modified inside the live-audio window?"""
    try:
        return (time.time() - path.stat().st_mtime) < SETTINGS.sweep_min_age_seconds
    except OSError:
        return False


def _has_audio(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 1024


# Re-exported so `probe_sample_rate` stays a `record.` name for callers and
# tests. Passed down explicitly into `rate_correction.resolve_corrections`
# (rather than that module importing it back) so a test's substitution here is
# actually honoured.
probe_sample_rate = rate_correction.probe_sample_rate


def _stereo_merge_cmd(
    recording: Recording, out_path: Path, wall_clock_seconds: float | None
) -> list[str]:
    """ffmpeg command for the two-track (stereo) merge path.

    `join` builds a true 2-channel file from two mono sources; `amerge` would
    work too but silently reorders channels for some layouts.
    """
    mic_correction, system_correction = rate_correction.resolve_corrections(
        recording.mic_path,
        recording.system_path,
        wall_clock_seconds,
        probe_seconds=probe_seconds,
        probe_sample_rate=probe_sample_rate,
    )
    target = _expected_seconds(recording, mic_correction, system_correction)
    pad = f"apad=whole_dur={target:.3f}" if target > 0 else "anull"
    filter_graph = (
        f"{rate_correction.track_filter(0, 'l', mic_correction)};"
        f"{rate_correction.track_filter(1, 'r', system_correction)};"
        f"[l]{pad}[lp];[r]{pad}[rp];"
        "[lp][rp]join=inputs=2:channel_layout=stereo[a]"
    )
    return [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(recording.mic_path),
        "-i",
        str(recording.system_path),
        "-filter_complex",
        filter_graph,
        "-map",
        "[a]",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]


def _expected_seconds(
    recording: Recording, mic_correction: int | None, system_correction: int | None
) -> float:
    """Length the merged file should have: the LONGER of the two tracks after any
    `asetrate` correction (a corrected track's real length is its declared length
    scaled by declared/corrected rate). `join` would otherwise cut the output to
    the shorter track."""

    def corrected(path: Path, correction: int | None) -> float:
        seconds = probe_seconds(path)
        if seconds <= 0 or not correction:
            return max(seconds, 0.0)
        declared = probe_sample_rate(path)
        return seconds * declared / correction if declared else seconds

    return max(
        corrected(recording.mic_path, mic_correction),
        corrected(recording.system_path, system_correction),
    )


def _mono_merge_cmd(source: Path, out_path: Path) -> list[str]:
    """ffmpeg command for the one-sided (mono) fallback merge path."""
    return [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(source),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]


def merge_shortfall(out_path: Path, wall_clock_seconds: float | None) -> float:
    """How much of the recording the merged file does NOT cover, as a fraction of
    wall clock (0.0 = full length, 0.5 = half of it is missing).

    A short merge is a recorder that stopped early, not a merge bug — the
    shorter track is padded now — so this is reported rather than raised. The
    version that raised once refused 70 minutes of a 126-minute call and told
    the user nothing could be reconstructed, while the audio sat in quarantine.
    """
    if not wall_clock_seconds or wall_clock_seconds <= 0:
        return 0.0
    merged_duration = probe_seconds(out_path)
    if merged_duration <= 0:
        return 0.0
    return max(0.0, (wall_clock_seconds - merged_duration) / wall_clock_seconds)


def merge_to_stereo(
    recording: Recording, out_path: Path, *, wall_clock_seconds: float | None = None
) -> tuple[Path, bool]:
    """Merge microphone (left) + system (right) into one 16 kHz stereo WAV.

    Returns `(path, stereo)` — `stereo` is False when only one track survived,
    in which case speaker labelling is not possible and the caller should skip
    `--diarize`.

    ffmpeg, not sox: AVAudioFile writes a float32 WAV whose header omits the
    extended fmt chunk, and sox reads that as an empty file.

    `wall_clock_seconds` is the caller's own elapsed-time measurement of the
    recording, independent of any audio file. When given it drives two guards:

      1. `rate_correction.resolve_corrections` trusts whichever track's own
         probed duration already agrees with wall clock, and corrects the OTHER
         track by borrowing that track's declared rate.
      2. Both tracks are padded with silence to the longer one before `join`, so
         a track that stopped early never truncates the other. One measured
         failure: the system tap died at 70 minutes while the microphone ran to
         112, and `join` threw away the 42-minute difference.

    Only the two-track path is guarded. The one-sided mono fallback is a
    deliberate, already-logged degrade and is not re-litigated here.
    """
    cmd, stereo = _merge_cmd(recording, out_path, wall_clock_seconds)
    _run_merge(cmd, out_path)
    return out_path, stereo


def _merge_cmd(
    recording: Recording, out_path: Path, wall_clock_seconds: float | None
) -> tuple[list[str], bool]:
    """`(cmd, stereo)` — the ffmpeg command for whichever merge path applies."""
    has_mic = _has_audio(recording.mic_path)
    has_system = _has_audio(recording.system_path)
    if not (has_mic or has_system):
        raise RecordError("both tracks are empty — recorder captured nothing")

    if has_mic and has_system:
        return _stereo_merge_cmd(recording, out_path, wall_clock_seconds), True

    # One-sided recording still beats nothing; transcribe it as mono.
    source = recording.mic_path if has_mic else recording.system_path
    _log.warning("only one track has audio (%s) — no speaker labels", source.name)
    return _mono_merge_cmd(source, out_path), False


def _run_merge(cmd: list[str], out_path: Path) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_path.exists():
        raise RecordError(f"ffmpeg merge failed: {result.stderr.strip()[:300]}")


def is_alive(recording: Recording) -> bool:
    """Is this recording's recorder process still running?

    Uses the settled lookup so a recorder that `open -n` has not yet put in the
    process table is not mistaken for a dead one; a genuine death pays that
    short wait exactly once.
    """
    return bool(_tap_pids_settled(recording))


class StallWatch:
    """Tracks whether a recorder is actually putting audio on disk.

    `is_alive` answers "does the process exist", which is a different and weaker
    question: a recorder that has stopped writing still passes it, and nothing
    else looks at the file until teardown. One recorder crashed 11 seconds into
    a 32-minute call and `is_alive` was happy for the other 31.

    One watch instance lives for the whole run and resets itself whenever it is
    handed a different recording, so a restarted recorder is judged on its own
    output, never its predecessor's.
    """

    def __init__(self) -> None:
        self._path: Path | None = None
        self._size = -1
        self._grew_at: datetime | None = None

    def is_stalled(self, recording: Recording, *, now: datetime | None = None) -> bool:
        """Has this recording's audio file stopped growing for too long?

        False while the file is still growing, and false for the whole grace
        window after the last growth — a recorder buffers, so a few seconds of a
        flat file size is normal and must not trigger a restart loop.
        """
        now = now or datetime.now()
        size = recording.system_path.stat().st_size if recording.system_path.exists() else 0
        if recording.system_path != self._path:
            self._path = recording.system_path
            self._size = size
            self._grew_at = now
            return False
        if size > self._size:
            self._size = size
            self._grew_at = now
            return False
        since = (now - (self._grew_at or now)).total_seconds()
        return since > SETTINGS.recorder_stall_seconds


def discard(recording: Recording) -> None:
    """Retire both raw tracks — unless `SETTINGS.keep_audio` is set."""
    if SETTINGS.keep_audio:
        _log.info("keeping raw audio (keep_audio): %s", recording.system_path.name)
        return
    for path in (recording.system_path, recording.mic_path):
        retire(path)


def probe_seconds(path: Path) -> float:
    """Duration of an audio file per ffprobe, or 0 when unreadable."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(json.loads(out.stdout)["format"]["duration"])
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return 0.0
