"""Sample-rate mismatch detection and correction between the two tracks.

The system-audio tap writes 48000 into its WAV header regardless of the device's
real capture rate. When the device is actually running at 24 kHz (Bluetooth HFP,
i.e. AirPods with the mic open) or 16 kHz (a Slack huddle), the resulting file
claims to be half or a third of its real length — and `ffmpeg`'s `join` truncates
to the shorter input, so the tail of the conversation disappears with no error.

The fix is not a fixed factor. Both measured failures share one root cause:
microphone and system tap come off the same device clock, so the system track's
TRUE rate is always whatever the microphone track declares.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

_log = logging.getLogger(__name__)

# How far a track's (or the merged file's) probed duration may drift from the
# true wall clock before it is treated as suspect. 2% comfortably clears
# ordinary ffprobe/ffmpeg rounding while still catching the measured failures
# (the corrupted track was off by 50%, not 2%).
DURATION_TOLERANCE = 0.02


def probe_sample_rate(path: Path) -> int | None:
    """Declared sample rate of an audio file's header, or `None` if unreadable.

    This is the DECLARED rate baked into the file header, not necessarily the
    true rate the samples were captured at — that mismatch is exactly what the
    duration-sanity check below exists to catch.
    """
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return int(json.loads(out.stdout)["streams"][0]["sample_rate"])
    except (json.JSONDecodeError, KeyError, ValueError, TypeError, IndexError):
        return None


def _within_tolerance(a: float, b: float) -> bool:
    return b > 0 and abs(a - b) / b <= DURATION_TOLERANCE


def _track_correction(
    path: Path,
    declared_duration: float,
    other_rate: int | None,
    wall_clock_seconds: float,
    *,
    probe_sample_rate,
) -> int | None:
    """The `asetrate` this track's real sample rate should be, or `None`.

    `other_rate` is the OTHER track's own declared rate, passed in only when
    that other track's OWN duration already agrees with wall clock — never trust
    an unverified rate as the correction target.

    Returns `None` (no correction applied) when there is no trustworthy other
    rate to borrow, OR when applying it would not actually bring this track's
    predicted duration within tolerance of wall clock. Guessing a number that
    doesn't fix the problem is worse than leaving it alone; the merged-output
    check in `record.merge_shortfall` is what then catches it.
    """
    if other_rate is None:
        return None
    declared_rate = probe_sample_rate(path)
    if not declared_rate:
        return None
    predicted_duration = declared_duration * declared_rate / other_rate
    if not _within_tolerance(predicted_duration, wall_clock_seconds):
        return None
    return other_rate


def track_filter(index: int, out_label: str, corrected_rate: int | None) -> str:
    """One `[N:a]...[label]` branch of the merge filter graph for one track."""
    prefix = f"asetrate={corrected_rate}," if corrected_rate else ""
    return f"[{index}:a]{prefix}aformat=channel_layouts=mono,aresample=16000[{out_label}]"


def _correct_and_log(
    path: Path,
    duration: float,
    other_rate: int | None,
    other_path: Path,
    wall_clock_seconds: float,
    *,
    probe_sample_rate,
) -> int | None:
    """`_track_correction` for one track, plus its warn/error log line."""
    correction = _track_correction(
        path, duration, other_rate, wall_clock_seconds, probe_sample_rate=probe_sample_rate
    )
    if correction:
        _log.warning(
            "%s: declared duration %.2fs vs wall clock %.2fs — borrowing %s's declared "
            "rate %d (asetrate)",
            path.name,
            duration,
            wall_clock_seconds,
            other_path.name,
            correction,
        )
    else:
        _log.error(
            "%s: declared duration %.2fs vs wall clock %.2fs — no trustworthy rate to "
            "correct with, leaving uncorrected",
            path.name,
            duration,
            wall_clock_seconds,
        )
    return correction


def resolve_corrections(
    mic_path: Path,
    system_path: Path,
    wall_clock_seconds: float | None,
    *,
    probe_seconds,
    probe_sample_rate=probe_sample_rate,
) -> tuple[int | None, int | None]:
    """`(mic_correction, system_correction)` — the `asetrate` to apply to each
    track, or `None` when a track needs none or can't be corrected.

    The track whose OWN probed duration already agrees with wall clock is
    trusted; the other borrows ITS declared rate. If neither track agrees with
    wall clock there is no trustworthy reference at all — both are left
    uncorrected and logged as an error, and the merged-duration check is what
    makes that failure loud instead of silent.

    `probe_seconds` / `probe_sample_rate` are passed in rather than resolved
    from this module's globals, so a caller can hand down its own — possibly
    faked in tests — versions of both.
    """
    if not wall_clock_seconds or wall_clock_seconds <= 0:
        return None, None

    mic_duration = probe_seconds(mic_path)
    system_duration = probe_seconds(system_path)
    mic_ok = mic_duration > 0 and _within_tolerance(mic_duration, wall_clock_seconds)
    system_ok = system_duration > 0 and _within_tolerance(system_duration, wall_clock_seconds)

    if mic_ok and system_ok:
        return None, None

    mic_rate = probe_sample_rate(mic_path) if mic_ok else None
    system_rate = probe_sample_rate(system_path) if system_ok else None

    mic_correction = None
    system_correction = None
    if not mic_ok and mic_duration > 0:
        mic_correction = _correct_and_log(
            mic_path,
            mic_duration,
            system_rate,
            system_path,
            wall_clock_seconds,
            probe_sample_rate=probe_sample_rate,
        )
    if not system_ok and system_duration > 0:
        system_correction = _correct_and_log(
            system_path,
            system_duration,
            mic_rate,
            mic_path,
            wall_clock_seconds,
            probe_sample_rate=probe_sample_rate,
        )
    return mic_correction, system_correction
