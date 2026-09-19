"""unmumble — clean, speaker-labelled transcripts from local Whisper on macOS.

Audio in, readable text out, nothing leaving the machine.

    from unmumble import corrections, quality_gates, transcribe
    from unmumble.settings import SETTINGS

    SETTINGS.whisper_model = Path("~/models/ggml-large-v3.bin").expanduser()
    raw = transcribe.transcribe(Path("call.wav"), lang="en", diarize=True)
    segments, counts = corrections.apply(raw)
    if quality_gates.garbage_reason(raw, segments, counts) is None:
        print(transcribe.render(segments))

The modules are independent: use `repetition` and `quality_gates` on segments
from any source, or `record` and `detect` with a different transcriber.
"""

from __future__ import annotations

from .settings import SETTINGS, Settings
from .types import (
    LOCAL_SPEAKER,
    MIC_SOURCE,
    REMOTE_SPEAKER,
    SYSTEM_SOURCE,
    Segment,
)

__version__ = "0.1.0"

__all__ = [
    "LOCAL_SPEAKER",
    "MIC_SOURCE",
    "REMOTE_SPEAKER",
    "SETTINGS",
    "SYSTEM_SOURCE",
    "Segment",
    "Settings",
    "__version__",
]
