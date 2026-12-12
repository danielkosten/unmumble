"""Every tunable in one place, with defaults that work out of the box.

`SETTINGS` is a module-level instance the other modules read at call time, so a
caller can change one field (or swap the whole object) without threading a
config argument through every function:

    from unmumble.settings import SETTINGS
    SETTINGS.whisper_model = Path("~/models/ggml-large-v3.bin").expanduser()

Nothing here reads the environment or a config file. If you want that, build a
`Settings` yourself and assign it to `unmumble.settings.SETTINGS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

_STATE_DIR = Path.home() / ".local" / "state" / "unmumble"

# Bundle ids of the apps whose microphone use means "a call is happening".
# Chromium/Electron apps hold the mic on a helper id under the parent, which
# `detect.meeting_app_for` resolves by longest matching prefix.
DEFAULT_MEETING_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "us.zoom.xos",
        "com.microsoft.teams",
        "com.microsoft.teams2",
        "com.tinyspeck.slackmacgap",
        "com.google.Chrome",
        "com.apple.Safari",
        "com.brave.Browser",
        "company.thebrowser.Browser",
        "com.hnc.Discord",
        "com.webex.meetingmanager",
    }
)


@dataclass
class Settings:
    # -- capture -----------------------------------------------------------
    # The signed AudioTap.app bundle that records the two tracks. See
    # https://github.com/danielkosten/audiotap — it must be launched through
    # LaunchServices (`open -a`), never by path, or macOS hands it silence.
    audiotap_app: Path = Path("/Applications/AudioTap.app")
    # The permission-free helper that reports which apps hold the microphone.
    audioprocs: Path = Path("/usr/local/bin/audioprocs")
    recordings_dir: Path = _STATE_DIR / "recordings"
    # Deleted audio is moved here rather than unlinked, and pruned after
    # `quarantine_retention_days`. A wrong "this is an orphan" call is then a
    # week's inconvenience instead of a lost meeting.
    quarantine_dir: Path = _STATE_DIR / "deleted-audio"
    quarantine_retention_days: int = 7
    # Never delete raw tracks (forensics).
    keep_audio: bool = False
    # Belt-and-braces stop so a recorder orphaned by a crashed parent cannot
    # fill the disk.
    max_recording_seconds: int = 4 * 60 * 60
    # A file written more recently than this belongs to a live recorder.
    sweep_min_age_seconds: int = 120
    # How long a recorder's output file may stop growing before it counts as
    # stalled. A process that exists is not a process that is recording.
    recorder_stall_seconds: int = 90

    # -- transcription -----------------------------------------------------
    whisper_cli: Path = Path("/opt/homebrew/bin/whisper-cli")
    whisper_model: Path = Path.home() / "models" / "ggml-large-v3.bin"
    # Silero VAD, in ggml form. Absent = transcription still runs, with a
    # warning and the silence hallucinations back.
    vad_model: Path = Path.home() / "models" / "ggml-silero-v5.1.2.bin"
    vad_max_speech_seconds: int = 10
    vad_min_silence_ms: int = 300
    # Optional markdown file of `| **TERM** | meaning |` rows, fed to whisper
    # as `--prompt`. None = no vocabulary prompt.
    glossary_path: Path | None = None
    # Off by default: when a vocabulary prompt is in use, transcribe the audio a
    # second time WITHOUT it and keep the plain run if the prompted one has fewer
    # than `prompt_cut_ratio` of its words. A prompt can make whisper stop early
    # and close with an invented line. This doubles transcription time.
    prompt_cut_check: bool = False
    prompt_cut_ratio: float = 0.9
    # Optional markdown file of `| Wrong | Canonical |` rows for the
    # deterministic post-pass. None = no correction pass.
    corrections_path: Path | None = None

    # -- quality gates -----------------------------------------------------
    # Share of raw segments removed by repetition collapse above which a
    # transcript is suspect (paired with the glyph share, never alone).
    garbage_collapse_ratio: float = 0.10
    garbage_glyph_share: float = 0.5
    # Share of the transcript one single line may occupy before it reads as a
    # hallucination rather than a meeting.
    garbage_dominant_line_share: float = 0.50
    # Below this many segments a share means nothing: "yeah / yeah / okay /
    # bye" is legitimately 100% one line.
    garbage_dominant_line_min_segments: int = 30
    # Above this share of segments from the microphone track, nobody else was
    # talking — this is narration, not a meeting.
    solo_narration_mic_share: float = 0.95

    # -- detection ---------------------------------------------------------
    meeting_bundle_ids: frozenset[str] = field(default_factory=lambda: DEFAULT_MEETING_BUNDLE_IDS)
    watcher_enabled: bool = True
    # Event-driven path: how long the mic must be held before "start", and how
    # long it must be free before "stop".
    start_debounce_seconds: float = 1.5
    stop_after_seconds: float = 30
    # Fallback path: consecutive one-shot polls instead of elapsed time.
    start_after_polls: int = 2
    stop_after_polls: int = 6
    watch_heartbeat_timeout_seconds: float = 30
    watch_restart_backoff_seconds: float = 30
    # How often the watcher child's word is checked against a fresh one-shot
    # read. A child can heartbeat happily while seeing nothing.
    watch_reconcile_seconds: float = 20
    # A wall clock that jumped this far past the monotonic clock means the Mac
    # slept, and a watcher child that lived through sleep is replaced.
    sleep_gap_seconds: float = 60


SETTINGS = Settings()
